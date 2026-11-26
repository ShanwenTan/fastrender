"""Paired proxy-to-RGB bridge on stock Wan2.2 TI2V-5B."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video

from solar_pairs import SolarPairs, read_clip, read_ref


def fix_reference(latent, reference):
    return torch.cat((reference, latent[:, :, 1:]), dim=2)


class ProxyBridge(DiffusionTrainingModule):
    def __init__(self, cfg, device):
        super().__init__()
        root = Path(cfg["model_dir"])
        index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=[
                ModelConfig(path=[str(root / name) for name in shards]),
                ModelConfig(path=str(root / "Wan2.2_VAE.pth")),
                ModelConfig(path=str(root / "models_t5_umt5-xxl-enc-bf16.pth")),
            ],
            tokenizer_config=ModelConfig(path=str(root / "google" / "umt5-xxl")),
            redirect_common_files=False,
        )
        self.pipe.freeze_except([])
        self.pipe.dit = self.add_lora_to_model(
            self.pipe.dit, cfg["lora_targets"], cfg["lora_rank"], upcast_dtype=torch.float32
        )
        self.endpoint_probability = cfg["endpoint_probability"]
        self.bridge_sigma = cfg["bridge_sigma"]
        self.source_frames = cfg.get("source_frames", cfg["frames"])
        self.temporal_padding = cfg["frames"] - self.source_frames

    @torch.no_grad()
    def encode_batch(self, videos, *, pad_to_model=False):
        prepared = []
        for frames in videos:
            if pad_to_model:
                # Wan's causal VAE consumes one initial frame, then groups of four.
                frames = frames + [frames[-1]] * self.temporal_padding
            prepared.append(self.pipe.preprocess_video(frames, device="cpu")[0])
        return self.pipe.vae.encode(prepared, device=self.pipe.device, tiled=False)

    @torch.no_grad()
    def conditions(self, proxies, references, prompts):
        proxy = self.encode_batch(proxies, pad_to_model=True)
        reference = self.encode_batch(([frame] for frame in references))
        ids, mask = self.pipe.tokenizer(list(prompts), return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(self.pipe.device), mask.to(self.pipe.device)
        context = self.pipe.text_encoder(ids, mask)
        context = context.masked_fill(~mask.bool().unsqueeze(-1), 0)
        return proxy, reference, context

    def endpoint(self, state, progress, reference, context, checkpoint=False):
        inputs = fix_reference(state.to(torch.bfloat16), reference.to(torch.bfloat16))
        timestep = inputs.new_tensor([1000.0 * (1.0 - progress)])
        velocity = self.pipe.model_fn(
            dit=self.pipe.dit, latents=inputs, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=checkpoint,
        )
        prediction = inputs.float() - (1.0 - progress) * velocity.float()
        return fix_reference(prediction, reference.float())

    def forward(self, pairs, progress=None, checkpoint=True):
        if isinstance(pairs, dict):
            pairs = (pairs,)
        source, reference, context = self.conditions(
            [pair["proxy"] for pair in pairs],
            [pair["reference"] for pair in pairs],
            [pair["prompt"] for pair in pairs],
        )
        target = self.encode_batch((pair["target"] for pair in pairs), pad_to_model=True).float()
        if source.shape != target.shape or reference.shape != target[:, :, :1].shape:
            raise ValueError(f"Source/target/reference latent shape mismatch for {[pair['id'] for pair in pairs]}")
        # Wan shares the per-token timestep vector within a local batch.
        if progress is None:
            progress = 0.0 if random.random() < self.endpoint_probability else 0.5
        state = source.float()
        if progress:
            state = self.interpolate(state, target, progress)
        prediction = self.endpoint(state, progress, reference, context, checkpoint)
        prediction, target = prediction[:, :, 1:], target[:, :, 1:]
        if not self.temporal_padding:
            return torch.nn.functional.mse_loss(prediction, target)
        # The last latent represents both original frames and repeated padding.
        last_weight = (4 - self.temporal_padding) / 4
        error = (prediction - target).square()
        full, partial = error[:, :, :-1], error[:, :, -1:]
        return (full.sum() + last_weight * partial.sum()) / (full.numel() + last_weight * partial.numel())

    def interpolate(self, source, target, progress):
        state = torch.lerp(source, target, progress)
        sigma = self.bridge_sigma * math.sqrt(progress * (1.0 - progress))
        return state + sigma * torch.randn_like(state) if sigma else state

    def export_lora(self, path):
        tensors = {key: param.detach().cpu().contiguous()
                   for key, param in self.pipe.dit.named_parameters() if param.requires_grad}
        save_file(tensors, str(path))

    def restore_lora(self, path):
        expected = {key for key, param in self.pipe.dit.named_parameters() if param.requires_grad}
        tensors = load_file(path)
        if set(tensors) != expected:
            raise ValueError("Checkpoint does not match this Wan LoRA configuration")
        self.pipe.dit.load_state_dict(tensors, strict=False)

    @torch.no_grad()
    def render(self, proxy, reference, prompt, steps):
        source, anchor, context = self.conditions([proxy], [reference], [prompt])
        prediction = self.endpoint(source, 0.0, anchor, context)
        if steps == 2:
            midpoint = torch.lerp(source.float(), prediction, 0.5)
            prediction = self.endpoint(midpoint, 0.5, anchor, context)
        video = self.pipe.vae.decode(prediction.to(torch.bfloat16), device=self.pipe.device, tiled=False)
        return self.pipe.vae_output_to_video(video[:, :, :self.source_frames])


def collate_pairs(rows):
    return tuple(rows)


def setup_data(cfg):
    data = SolarPairs(
        cfg["dataset_dir"], cfg["selected_shards"], cfg.get("source_frames", cfg["frames"]),
        cfg["width"], cfg["height"], cfg["fps"], require_full_clip="source_frames" in cfg,
    )
    if "expected_pairs" in cfg and len(data) != cfg["expected_pairs"]:
        raise ValueError(f"Expected {cfg['expected_pairs']} training pairs, found {len(data)}")
    return data


def training_loop(cfg):
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False)],
    )
    set_seed(cfg["seed"], device_specific=True)
    dataset = setup_data(cfg)
    micro_batch_size = cfg.get("micro_batch_size", 1)
    if micro_batch_size < 1:
        raise ValueError("micro_batch_size must be positive")
    global_batch = micro_batch_size * accelerator.num_processes * cfg["gradient_accumulation_steps"]
    expected_batch = cfg.get("global_batch_size", global_batch)
    if global_batch != expected_batch:
        raise ValueError(f"Actual global batch {global_batch} differs from configured {expected_batch}")
    loader = DataLoader(
        dataset, batch_size=micro_batch_size, shuffle=True, drop_last=cfg.get("drop_last", True),
        num_workers=cfg["data_workers"], collate_fn=collate_pairs,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        persistent_workers=cfg["data_workers"] > 0,
    )
    model = ProxyBridge(cfg, accelerator.device)
    trainable = list(model.trainable_modules())
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    steps = 0
    out = Path(cfg["output_dir"])
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        (out / "training_config.json").write_text(json.dumps(cfg, indent=2))
        print(
            f"Source frames: {dataset.frames}  FPS: {dataset.fps}  "
            f"Source clip duration: {dataset.frames / dataset.fps:.3f}s  "
            f"VAE input frames: {cfg['frames']}  Batches per epoch: {len(loader)}",
            flush=True,
        )
        print(
            f"Samples: {len(dataset)}  Trainable parameters: {sum(p.numel() for p in trainable):,}  "
            f"GPUs: {accelerator.num_processes}  Micro-batch/GPU: {micro_batch_size}  "
            f"Accumulation: {cfg['gradient_accumulation_steps']}  Global batch: {global_batch}",
            flush=True,
        )
    started_at = time.monotonic()
    optimizer.zero_grad()
    for epoch in range(cfg["epochs"]):
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        model.train()
        # Use fixed VAE and text-encoder inference behavior throughout training.
        accelerator.unwrap_model(model).pipe.vae.eval()
        accelerator.unwrap_model(model).pipe.text_encoder.eval()
        for pairs in loader:
            with accelerator.accumulate(model):
                loss = model(pairs)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable, cfg["gradient_clip"])
                optimizer.step()
                optimizer.zero_grad()
            if not accelerator.sync_gradients:
                continue
            steps += 1
            if steps == 1 or steps % cfg["log_every"] == 0:
                mean_loss = accelerator.reduce(loss.detach(), reduction="mean").item()
                if not math.isfinite(mean_loss):
                    raise RuntimeError(f"Non-finite loss at optimizer step {steps}: {mean_loss}")
                if accelerator.is_main_process:
                    elapsed = time.monotonic() - started_at
                    print(f"epoch={epoch+1} step={steps} bridge_loss={mean_loss:.5f} elapsed_s={elapsed:.1f}", flush=True)
            if steps % cfg["save_every"] == 0:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    accelerator.unwrap_model(model).export_lora(out / f"step-{steps:06d}.safetensors")
            if steps >= cfg["max_steps"]:
                break
        if steps >= cfg["max_steps"]:
            break
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.unwrap_model(model).export_lora(out / "last.safetensors")
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_magpie_full_b32.json")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("train")
    check = sub.add_parser("preflight")
    check.add_argument("--sample", type=int, default=0)
    render = sub.add_parser("render")
    render.add_argument("--proxy", required=True)
    render.add_argument("--reference", required=True)
    render.add_argument("--prompt", required=True)
    render.add_argument("--lora", required=True)
    render.add_argument("--output", required=True)
    render.add_argument("--steps", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if (cfg["frames"] < 5 or cfg["frames"] % 4 != 1 or cfg["width"] % 32 or cfg["height"] % 32):
        raise ValueError("Wan2.2 TI2V requires 4k+1 frames and spatial dimensions divisible by 32")
    source_frames = cfg.get("source_frames", cfg["frames"])
    if not 0 <= cfg["frames"] - source_frames <= 3:
        raise ValueError("VAE input length must be the next 4k+1 length at or above the source length")
    if args.mode == "train":
        training_loop(cfg)
    elif args.mode == "preflight":
        set_seed(cfg["seed"])
        dataset = setup_data(cfg)
        sample = dataset[args.sample]
        model = ProxyBridge(cfg, "cuda")
        loss = model(sample, progress=0.0)
        if not (loss.requires_grad and torch.isfinite(loss).item()):
            raise RuntimeError("One-step loss must be finite and connected to the LoRA graph")
        print(f"PREFLIGHT OK pairs={len(dataset)} sample={sample['id']} loss={loss.item():.6f} optimizer_steps=0", flush=True)
    else:
        size = (cfg["width"], cfg["height"])
        proxy, _ = read_clip(
            args.proxy, source_frames, size, cfg["fps"], require_full_clip="source_frames" in cfg,
        )
        reference = read_ref(args.reference, size)
        model = ProxyBridge(cfg, "cuda").eval()
        model.restore_lora(args.lora)
        frames = model.render(proxy, reference, args.prompt, args.steps)
        save_video(frames, args.output, fps=cfg["fps"], quality=5)


if __name__ == "__main__":
    main()
