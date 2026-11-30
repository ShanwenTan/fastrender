# FastRender · Wan2.2 Proxy → RGB Bridge

把引擎或 LLM 生成的结构代理视频渲染成 RGB 视频。训练输入是**代理视频、prompt、RGB 首帧**，监督是逐帧对齐的 RGB 视频。模型以代理 latent 为渲染起点，用 Wan2.2-TI2V-5B 的 DiT 学习 RGB 端点。默认推理进行 **1 次 DiT 前向**，也支持 2 次前向。

训练先用 Magpie 短片做视觉对齐，再用完整 **158 帧、24 FPS、约 6.58 秒**片段做时序训练。训练尺寸为 **576×320**。LLM 或场景引擎负责上游代理视频生成，本仓库接收其 MP4 输出。

~~~text
proxy.mp4 ── 冻结的 Wan VAE ────── proxy latent ──┐
首帧 PNG ─── 冻结的 Wan VAE ────── 首帧 latent ─────┼─ Wan DiT + LoRA ─ RGB latent ─ VAE 解码 ─ RGB MP4
prompt ──── 冻结的 UMT5 ───────── 文本特征 ────────┘
RGB 真值 ─── 冻结的 Wan VAE ────── 训练时的端点监督
~~~

[数学过程与训练行为](docs/bridge.md) · [数据格式和目录结构](docs/data.md) · [全片训练配置](configs/train_magpie_full_b32.json)

## 1. 环境

复现环境是 Linux、Python 3.12、CUDA 13.0 PyTorch 和支持 BF16 的 NVIDIA GPU。全片配置在单机 8 张 H200 上使用，每卡 4 条视频。训练 launcher 使用 PyTorch DDP 和 Accelerate。

~~~bash
python3.12 -m venv envs/llm-w
source envs/llm-w/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
~~~

依赖文件固定了运行所用的 DiffSynth-Studio commit，以及训练、解码和推理的主要依赖。预装 PyTorch 的集群可使用与驱动匹配的 CUDA wheel，并保留上述 Torch 和 TorchVision 版本组合。[PyTorch 版本安装表](https://pytorch.org/get-started/previous-versions/)

## 2. 模型与数据的位置

| 资产 | 默认本地路径 | 来源 |
| --- | --- | --- |
| Wan2.2-TI2V-5B 原始权重、VAE、UMT5 和 tokenizer | `models/Wan2.2-TI2V-5B/` | [ModelScope](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) |
| SolarRenderer 的 Magpie 分片 | `data/SolarRenderer-Data/train/magpie/` | [数据卡](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data) · [GitCode 镜像](https://gitcode.com/hf_mirrors/Enderfga/SolarRenderer-Data) |
| FastRender 重构训练集 | `data/FastRender/` | 重写后的 prompt 索引与原始 Magpie 分片的目录链接 |
| 有序 shard 清单 | `configs/magpie_all_shards.json` | 已随代码提供 |
| 训练导出的 LoRA | `output/wan22-proxy-bridge-magpie-stage{1,2}-*/` | 本地训练生成 |

数据使用 Magpie 原始 WebDataset `.tar`。仓库清单固定 `magpie-00000.tar` 到 `magpie-00179.tar` 的顺序。模型文件名、数据版本、四件套格式和自制代理视频要求见[数据文档](docs/data.md)。模型与数据由使用者按各自上游条款获取。配置的 `model_dir`、`dataset_dir`、`selected_shards`、`output_dir` 均可指向绝对路径。相对路径以仓库根目录为基准运行。

### 生成 FastRender 的 prompt 索引

首次在 Linux 上准备数据时，将原始 Magpie tar 放到上表的来源目录，然后建立训练入口。

~~~bash
mkdir -p data/FastRender/train
ln -sT ../../SolarRenderer-Data/train/magpie data/FastRender/train/magpie
python prompt_rewrite.py --config configs/train_magpie_full_b32.json
~~~

`dataset_dir` 指向 `data/FastRender/`，其中 `train/magpie` 链接到原始分片。脚本通过该链接读取 Magpie tar 中的原始标注，CPU 上生成 `data/FastRender/magpie_prompts.jsonl`，路径可用 `prompt_index` 配置。首行是原始和重写文本的 UMT5 token 统计，后续每行对应一条原视频 ID、角色改写后的 prompt 和 token 数。两个训练阶段共用同一份索引，短片继续沿用所在原视频的描述。

改写从摘要和视觉细节中提取目标描述，按原样本的参考组合解析媒体编号，用代理和 RGB 首帧的职责替代 H3 固定模板，移除独立的声音和音乐段落。去重只处理摘要和详细描述间完全重复的句子。训练按 ID 读取新索引，出现缺失时报告具体样本。

训练和渲染均以完整 token 化为准，关闭截断。索引内最长 token 数只作为共同的 padding 下限。传入更长文本时会自动扩大序列。填充 token 在 UMT5 后清零。默认配置下，渲染也读取索引首行以采用相同的 padding 下限。新的推理 prompt 可直接用自然语言描述代理约束、首帧外观和目标 RGB 效果。

## 3. 两阶段训练

先按原视频 ID 和固定 `split_seed` 划分 Magpie，同一条原视频的所有切片只属于一个阶段。两个阶段合计覆盖 30,597 条原视频。

| 配置 | 阶段一 `short` · 视觉对齐 | 阶段二 `full` · 全片训练 |
| --- | --- | --- |
| 原视频 | 9,600 条 | 剩余 20,997 条 |
| 实际样本 | 48,000 段，每条原视频等时间切 5 段 | 20,997 条完整视频 |
| 真实帧 / VAE 输入 | 31 或 32 帧 / 33 帧 | 158 帧 / 161 帧 |
| 输入时长 | 约 1.29–1.33 秒 | 约 6.58 秒 |
| 起始权重 | 原始 Wan2.2 + 新建 LoRA | 原始 Wan2.2 + 阶段一的 `last.safetensors` |
| 优化器步数 | 1,500 步，正好覆盖全部切片一次 | 1,200 步，第一遍全量数据需要 657 步 |

两个阶段都使用 576×320、24 FPS，8 卡 × 每卡 4 条 × 累积 1 次 = 全局 batch 32。DiT 的 `q`、`k`、`v`、`o`、`ffn.0`、`ffn.2` 使用 rank-125 LoRA，共 314,880,000 个可训练参数，占 Wan DiT 主干的 6.2979%。优化器使用 BF16 混合精度和 FP32 LoRA 权重，AdamW 的学习率为 `1e-4`，weight decay 为 `0.01`，梯度裁剪为 `1.0`。阶段二载入阶段一的 LoRA，并新建 AdamW。

在 `llm-w` 环境中，可先在单卡上检查短片阶段的一个样本。`preflight` 只做一次前向，优化器步数为零。

~~~bash
CUDA_VISIBLE_DEVICES=0 python train_bridge.py \
  --config configs/train_magpie_full_b32.json preflight --stage short --sample 0
~~~

下面的命令顺序执行两个阶段。阶段一正常完成并写出最终 LoRA 后，launcher 才会启动阶段二。

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash scripts/train_curriculum.sh configs/train_magpie_full_b32.json 8
~~~

可用 `bash scripts/train.sh configs/train_magpie_full_b32.json 8 short` 和 `bash scripts/train.sh configs/train_magpie_full_b32.json 8 full` 分开启动。单独启动 `full` 时，需要已有阶段一的最终 LoRA。两个阶段分别输出到 `output/wan22-proxy-bridge-magpie-stage1-short-b32/` 和 `output/wan22-proxy-bridge-magpie-stage2-full-b32/`。顺序 launcher 在 `logs/` 下为两个阶段各写一份日志。每个阶段的第 1 步和之后每 10 步记录 batch loss，每 100 步导出 LoRA，结束时写 `last.safetensors`。

多卡进程数、`micro_batch_size`、`gradient_accumulation_steps` 与 `global_batch_size` 要相互匹配。使用其他数据时，同步更新 shard 清单、原视频总数 `expected_pairs` 和 `curriculum` 中的阶段设置。省略 stage 参数的 `scripts/train.sh` 保留原来的独立全量训练入口。LoRA 文件保存模型适配器，精确恢复训练所需的优化器及随机数状态需要另存。

### 每步指标和 W&B

主进程在每个优化器步将数值指标写入阶段输出目录的 `metrics/<运行名>.jsonl`，重跑会产生独立文件。记录跨卡、跨梯度累积批次的样本加权 loss、起点和中点各自的 loss 和起点样本比例、裁剪前梯度范数、学习率、样本和真实帧数、耗时、吞吐以及各卡显存的最大值。某一步没有采到某个桥接位置时，该位置的 loss 缺省。`log_every` 继续控制终端摘要频率。

服务器上的 `llm-w` 环境完成 `wandb login` 后，在原有启动命令前加上以下环境变量即可同步，并在终端看到运行 URL。两阶段各产生一个 run。可用 `WANDB_ENTITY`、`WANDB_RUN_GROUP` 和 `WANDB_NAME` 设置组织、分组和名称。

~~~bash
WANDB_MODE=online WANDB_PROJECT=fastrender bash scripts/train_curriculum.sh configs/train_magpie_full_b32.json 8
~~~

默认保留本地 JSONL。`WANDB_MODE=offline` 还会保存可用 `wandb sync` 上传的离线记录。W&B 初始化失败时继续写本地指标。W&B 的系统监控按时间采样，训练指标按优化器步记录。

### 每 100 步的固定验证出片

首次在服务器准备验证数据时运行以下命令。

~~~bash
python validation.py --config configs/train_magpie_full_b32.json
~~~

它从 [SolarRenderer 的 Magpie held-out 集](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data#contents) 获取配置固定的 5 个 case。每个 case 在 `data/FastRender/validation/magpie/` 下保存代理 `condition.mp4`、RGB 首帧 `first_frame.png`、改写后的 `prompt.txt` 和 RGB 真值 `render.mp4`。这些数据独立于训练索引。

阶段一和阶段二每到 `save_every`（默认 100 个优化器步），都会保存对应的 LoRA，再串行生成这 5 条 **158 帧、24 FPS** 的单步渲染。全片验证在两个阶段使用同一组输入和尺寸。输出目录为 `<阶段输出目录>/validation/step-000100/`，其中 `cases.json` 关联生成视频、对应权重、代理、首帧、prompt 和 RGB 真值。验证只读取代理、首帧和 prompt 来生成，RGB 真值供对照观看。

## 4. 一步或两步渲染

准备 158 帧、24 FPS 的代理 MP4、与第 1 帧配准的 RGB PNG、prompt 和训练导出的 LoRA。以下命令输出 158 帧 RGB 视频。

~~~bash
CUDA_VISIBLE_DEVICES=0 python train_bridge.py \
  --config configs/train_magpie_full_b32.json render \
  --proxy /path/to/clip.condition.mp4 \
  --reference /path/to/clip.first_frame.png \
  --prompt "The camera tracks a small blue cart through a sunlit courtyard." \
  --lora output/wan22-proxy-bridge-magpie-stage2-full-b32/last.safetensors \
  --output rendered.mp4 \
  --steps 1
~~~

`--steps 2` 会用第一次预测与代理 latent 的中点再跑一次 DiT。一次或两次均按相同的模型和数据配置加载。

显式指定 `--proxy-type` 可选择 `graybox`（白模或灰模）、`semantic`、`depth` 或 `coarse_mesh`。省略参数时使用配置的 `default_proxy_type`，Magpie 配置设为 `graybox`。程序把类型标签和固定说明加到原始 prompt 上。其他类型需要对应的配对监督。[代理格式与混合训练](docs/data.md#代理类型与混合训练)

## 项目文件

| 路径 | 内容 |
| --- | --- |
| `train_bridge.py` | VAE 与 UMT5 条件编码、bridge 损失、DDP 训练、LoRA 导出、预检与渲染 |
| `solar_pairs.py` | shard 索引、完整片段解码、帧时间对齐和 prompt 读取 |
| `prompt_rewrite.py` | 角色改写、文本索引和无截断 token 化 |
| `proxy_types.py` | 四种代理类型的标签与固定说明 |
| `configs/` | 全片实验默认配置、180 个 shard 路径 |
| `scripts/train_curriculum.sh` | 顺序启动阶段一和阶段二 |
| `scripts/train.sh` | 启动指定阶段或独立全量训练的单机 DDP |
| `examples/clip.json` | 自制数据元信息示例 |
| `docs/` | 数学原理、数据约定和外部资产的目录布局 |

上游 [Wan2.2](https://github.com/Wan-Video/Wan2.2) · [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) · [SolarRenderer](https://github.com/Enderfga/SolarRenderer)
