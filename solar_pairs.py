"""Frame-aligned Magpie pairs from the SolarRenderer WebDataset shards."""

import io
import json
import re
import tarfile
from pathlib import Path

import av
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def clean_prompt(value):
    text = str(value or "").strip()
    match = re.search(r"(?im)^\s*(?:summary|caption|description)\s*:", text)
    if match and "subject_definitions" in text[:match.start()].lower():
        text = text[match.end():].strip()
    text = re.sub(r"(?i)[<\[]\s*(?:video|image|shot)\s*\d+\s*[>\]]", "the scene", text)
    text = re.sub(r"\[(?:keyframe completion|reference guided)\]", "", text, flags=re.I)
    return " ".join(text.split())


def read_clip(source, num_frames, size, fps, *, require_full_clip=False):
    with av.open(source) as container:
        stream = container.streams.video[0]
        if not stream.average_rate or abs(float(stream.average_rate) - fps) > 0.05:
            raise ValueError(f"Expected {fps} FPS, got {stream.average_rate}")
        frames, stamps = [], []
        for frame in container.decode(stream):
            frames.append(ImageOps.fit(frame.to_image().convert("RGB"), size, Image.Resampling.BICUBIC))
            stamps.append(frame.time)
            if not require_full_clip and len(frames) == num_frames:
                break
    if len(frames) != num_frames:
        raise ValueError(f"Expected {num_frames} decoded frames, got {len(frames)}")
    return frames, stamps


def read_ref(source, size):
    with Image.open(source) as image:
        return ImageOps.fit(image.convert("RGB"), size, Image.Resampling.BICUBIC)


class SolarPairs(Dataset):
    def __init__(self, root, selected, frames, width, height, fps, *, require_full_clip=False):
        self.root = Path(root)
        self.frames = frames
        self.size = (width, height)
        self.fps = fps
        self.require_full_clip = require_full_clip
        self.records = []
        self.members = {}
        for name in json.loads(Path(selected).read_text()):
            shard = self.root / name
            if not shard.is_file():
                if self.require_full_clip:
                    raise FileNotFoundError(shard)
                continue
            with tarfile.open(shard, "r:") as archive:
                members = {entry.name: entry for entry in archive if entry.isfile()}
                for entry in members.values():
                    if not entry.name.endswith(".json"):
                        continue
                    key = entry.name[:-5]
                    required = ("condition.mp4", "render.mp4", "first_frame.png")
                    if any(f"{key}.{suffix}" not in members for suffix in required):
                        continue
                    with archive.extractfile(entry) as contents:
                        metadata = json.load(contents)
                    prompt = clean_prompt(metadata.get("prompt"))
                    if prompt:
                        self.records.append((shard, key, prompt))
            self.members[shard] = members
        if not self.records:
            raise ValueError("No complete Magpie pairs with prompts in the selected shards")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        shard, key, prompt = self.records[index]
        with shard.open("rb") as archive:
            def member(suffix):
                info = self.members[shard][f"{key}.{suffix}"]
                archive.seek(info.offset_data)
                return io.BytesIO(archive.read(info.size))

            proxy, proxy_time = read_clip(
                member("condition.mp4"), self.frames, self.size, self.fps,
                require_full_clip=self.require_full_clip,
            )
            target, target_time = read_clip(
                member("render.mp4"), self.frames, self.size, self.fps,
                require_full_clip=self.require_full_clip,
            )
            ref = read_ref(member("first_frame.png"), self.size)
        if any(t is None or u is None or abs(t-u) > 0.5/self.fps for t, u in zip(proxy_time, target_time)):
            raise ValueError(f"Video timestamps do not align for {key}")
        return {"id": key, "proxy": proxy, "target": target, "reference": ref, "prompt": prompt}
