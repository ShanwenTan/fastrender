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
data/SolarRenderer-Data/
└── train/magpie/
    ├── magpie-00000.tar
    ├── magpie-00001.tar
    ├── …
    └── magpie-00179.tar
~~~

每个 shard 是可随机 seek 的普通 tar。同一样本的四个成员使用相同路径前缀，即样本 ID。允许 tar 内部有目录前缀。如下所示。

~~~text
scene_example_000001.condition.mp4
scene_example_000001.render.mp4
scene_example_000001.first_frame.png
scene_example_000001.json
~~~

| tar 成员 | 训练字段 | 含义 |
| --- | --- | --- |
| `*.condition.mp4` | `proxy` | 结构代理视频，RGB 编码的灰盒画面也适用 |
| `*.render.mp4` | `target` | 与代理视频逐帧对应的 RGB 标签 |
| `*.first_frame.png` | `reference` | 对齐监督视频第一帧的 RGB 条件图 |
| `*.json` | `prompt` | UTF-8 JSON，必需的 `prompt` 是非空字符串，其他元字段可保留 |

[元信息示例](../examples/clip.json) 只展示格式。载入后的训练行是 `{"id": key, "proxy": list[PIL.Image], "target": list[PIL.Image], "reference": PIL.Image, "prompt": str}`。一张卡的 DataLoader 把 4 行组成一个 tuple，再送入 VAE 和文本 encoder。损失由预测的 RGB latent 和对应的真值 latent 计算。

### 从自制代理视频迁移

- 代理和监督视频需要同视角、同时间轴。训练检查两段视频的 frame timestamps，差值容忍度为半帧。
- 默认配置要求两段视频都恰有 158 帧，平均帧率为 24 FPS。每个 clip 会解码到结尾。首帧图、代理和监督会用相同的 `ImageOps.fit` 规则居中裁缩到 576×320。
- 自制数据建议让代理与标签的原始宽高一致。使用同样的四件套打包成普通 tar，再把 shard 写入独立清单，并配置正确的 `dataset_dir` 与 `expected_pairs`。
- 固定为其他片段长度时，可设置 `source_frames=T`，并将 `frames` 设为大于等于 `T` 的最小 `4k+1`。模型输入空间尺寸应能整除 32。训练与渲染使用相同的长度和帧率约定。

RGB 视频、代理 MP4、首帧图、模型权重和本地输出都由使用者放在相应路径。
