# 数据约定与外部资产

## Wan2.2-TI2V-5B

将 [Wan2.2-TI2V-5B](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) 原始 PyTorch snapshot 置于 `model_dir`。训练用的是官方 TI2V-5B DiT、Wan2.2 VAE 和 UMT5-XXL encoder。代码从权重 index 的 `weight_map` 读取实际分片名。示例配置所用 snapshot 的目录如下。

~~~text
models/Wan2.2-TI2V-5B/
├── diffusion_pytorch_model.safetensors.index.json
├── diffusion_pytorch_model-00001-of-00003.safetensors
├── diffusion_pytorch_model-00002-of-00003.safetensors
├── diffusion_pytorch_model-00003-of-00003.safetensors
├── Wan2.2_VAE.pth
├── models_t5_umt5-xxl-enc-bf16.pth
└── google/umt5-xxl/
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── spiece.model
~~~

## Magpie 训练分片

本实验从 [SolarRenderer-Data](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data) 的 Magpie 子集取样，数据版本记录为 `607df0191a6b928694a4abb226e262a279105f3b`。原运行通过 [GitCode 数据镜像](https://gitcode.com/hf_mirrors/Enderfga/SolarRenderer-Data) 获取完整原始 tar。选择下载源后，把分片放在同样的相对路径下。配置引用的 [shard 清单](../configs/magpie_all_shards.json) 是相对于 `dataset_dir` 的路径数组。

~~~text
data/
├── SolarRenderer-Data/
│   └── train/magpie/
│       ├── magpie-00000.tar
│       ├── …
│       └── magpie-00179.tar
└── FastRender/
    ├── magpie_prompts.jsonl
    └── train/
        └── magpie -> ../../SolarRenderer-Data/train/magpie
~~~

`data/FastRender/` 是默认 `dataset_dir`。其中 `magpie_prompts.jsonl` 是 `prompt_rewrite.py` 生成的文本索引，首行记录 token 统计，每条记录以原视频 ID 关联 tar 中的媒体。`train/magpie` 的相对目录链接让原格式的 shard 清单直接可用。首次准备时按 [README](../README.md#生成-fastrender-的-prompt-索引) 建立链接并生成索引。

每个 shard 是可随机 seek 的普通 tar。同一样本的四个成员使用相同路径前缀，即样本 ID。允许 tar 内部有目录前缀。如下所示。

~~~text
scene_example_000001.condition.mp4
scene_example_000001.render.mp4
scene_example_000001.first_frame.png
scene_example_000001.json
~~~

| tar 成员 | 训练字段 | 含义 |
| --- | --- | --- |
| `*.condition.mp4` | `proxy` | 已渲成普通三通道视频的结构代理 |
| `*.render.mp4` | `target` | 与代理视频逐帧对应的 RGB 标签 |
| `*.first_frame.png` | `reference` | 对齐监督视频第一帧的 RGB 条件图 |
| `*.json` | `prompt`, `proxy_type` | UTF-8 标注与可选代理类型。配置 `prompt_index` 时，正文按原视频 ID 从索引读取 |

[元信息示例](../examples/clip.json) 只展示格式。载入后的训练行是 `{"id": key, "proxy": list[PIL.Image], "target": list[PIL.Image], "reference": PIL.Image, "prompt": str}`。一张卡的 DataLoader 把 4 行组成一个 tuple，再送入 VAE 和文本 encoder。损失由预测的 RGB latent 和对应的真值 latent 计算。

## 代理类型与混合训练

四种类型使用同一个 MP4 输入、Wan VAE 和 bridge。标签以及一句保留规则会与正文拼接为同一条 prompt。

| `proxy_type` | `condition.mp4` 的内容 | 数据要求 |
| --- | --- | --- |
| `graybox` | 使用简单材质的白模或灰模渲染 | 保持逐帧相机、场景大形状和人物运动对齐 |
| `semantic` | 用固定调色板表示逐像素类别的视频 | 同一类别跨片段和帧使用同一颜色，尽量保留导出时的类别边界。加载使用最近邻缩放 |
| `depth` | 用固定映射把相机可见表面的深度编码成的可视视频 | 同一训练集统一深度方向、映射、尺度和无效像素约定。准备数据时将原始浮点深度转换为视频 |
| `coarse_mesh` | 简化网格按目标相机逐帧渲染的视频 | 保持网格、相机和可见物体的动画对齐。准备数据时将网格渲成视频 |

Magpie 配置通过 `"default_proxy_type": "graybox"` 统一标注白模样本，原始 tar 和 prompt 索引可以直接复用。混合训练时，设置 `"typed_proxies": true`，并在 tar 样本的 `*.json` 里声明 `"proxy_type": "semantic"` 等字段。样本声明优先，缺失时使用配置默认值。若混合配置省略默认值，缺失类型的旧样本按 `graybox` 处理。两阶段切片继承原视频类型。配置 `prompt_index` 时，索引须覆盖所选的每个样本 ID。自制数据也可省略 `prompt_index`，直接使用元数据中的正文。标签和固定说明在编码前添加。

推理通过 `--proxy-type` 覆盖默认类型。验证也使用默认类型，自备验证媒体可在 `validation.proxy_types` 中按 case ID 覆盖，例如 `{"semantic/scene01": "semantic"}`。验证索引记录该类型和送入模型的完整 prompt。`validation.py` 的下载流程仍用于官方 Magpie 验证集。

## 两阶段如何切分

`split_seed` 和原视频 ID 决定稳定的划分顺序。第一阶段取 9,600 条，其余 20,997 条全部进入第二阶段。`expected_pairs` 检查划分前的总数，下游日志会单独记录各阶段的原视频数和样本数。

第一阶段的 5 段边界四舍五入到最近的帧。以 0 为起点，每段区间为左闭右开。

| 段 | 帧范围 | 真实帧 | RGB 引导图 |
| --- | --- | --- | --- |
| 1 | `[0, 32)` | 32 | 原 `first_frame.png` |
| 2 | `[32, 63)` | 31 | 监督视频第 32 帧 |
| 3 | `[63, 95)` | 32 | 监督视频第 63 帧 |
| 4 | `[95, 126)` | 31 | 监督视频第 95 帧 |
| 5 | `[126, 158)` | 32 | 监督视频第 126 帧 |

每段的代理和监督使用同一范围，继承所在原视频的 prompt。切片在 DataLoader 读取时完成，直接使用已有 tar。第二阶段每条仍读取完整的 158 帧并使用原 RGB 首帧图。

## 从自制代理视频迁移

- 代理和监督视频需要同视角、同时间轴。训练检查两段视频的 frame timestamps，差值容忍度为半帧。
- 默认配置要求两段视频都恰有 158 帧，平均帧率为 24 FPS。每个 clip 会解码到结尾。首帧图、代理和监督会用相同的 `ImageOps.fit` 规则居中裁缩到 576×320。
- 自制数据建议让代理与标签的原始宽高一致。使用同样的四件套打包成普通 tar，再把 shard 写入独立清单，并配置正确的 `dataset_dir` 与 `expected_pairs`。
- 固定为其他片段长度时，可设置 `source_frames=T`，并将 `frames` 设为大于等于 `T` 的最小 `4k+1`。模型输入空间尺寸应能整除 32。训练与渲染使用相同的长度和帧率约定。

RGB 视频、代理 MP4、首帧图、模型权重和本地输出都由使用者放在相应路径。
