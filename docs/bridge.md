# 从代理 latent 到 RGB latent

## 1. 对齐与编码

设 `P` 为代理视频，`Y` 为逐帧配对的 RGB 真值，`I_0` 为 RGB 首帧，`p` 为清洗后的 prompt。记冻结的 Wan VAE encoder 为 $E$，冻结的 UMT5 文本 encoder 为 $T$。

$$
b=E(P), \qquad x=E(Y), \qquad a=E(I_0), \qquad c=T(p).
$$

前两个编码以当前训练样本为输入，首帧单独编码。Wan2.2 的因果 VAE 每段先编码一帧，再按 4 帧为一组处理。

- 阶段一将 31 或 32 个真实帧按需补到 33 帧，得到 9 个时序 latent。
- 阶段二将 158 个真实帧补到 161 帧，得到 41 个时序 latent。

两阶段都使用 576×320。视频 latent 的空间大小为 36×20，Wan DiT 的空间 patch 为 2×2，每个时序位置对应 180 个 token，因此每条训练样本分别包含 1,620 或 7,380 个 token。

## 2. Bridge 与端点回归

用 $s$ 表示由代理侧到 RGB 侧的进度。每个 rank 的本地 batch 共用一个 $s$，其离散分布为 $P(s=0)=0.75$ 和 $P(s=0.5)=0.25$。

$$
z_s=(1-s)b+s x+0.005\sqrt{s(1-s)}\,\epsilon, \qquad \epsilon \sim \mathcal N(0,I).
$$

所以 $s=0$ 的输入恰好是代理 latent。$s=0.5$ 的样本含有真值方向的中点监督和小幅噪声。记 $A(z,a)$ 为沿时间轴把第 0 个 latent 替换为首帧 latent $a$。先令 $u_s=A(z_s,a)$，再送入 DiT。Wan 的 非首帧 token timestep 为 $1000(1-s)$；首帧 token 使用模型原生的零 timestep。DiT 输出速度 $v_\theta$，训练使用预测出的 RGB 端点计算误差。

$$
\hat x_s=A\bigl(u_s-(1-s)\,v_\theta(u_s,1000(1-s),c),a\bigr).
$$

训练目标是按样本归一化的 RGB 端点 MSE。令每条视频的时序 latent 个数为 $M$，每个时序位置的元素数为 $d$。首帧权重 $w_{n,0}=0$，没有填充的后续位置权重为 1。末组权重是其中真实帧数除以 4。

$$
\mathcal L=\frac{1}{B}\sum_{n=1}^{B}
 \frac{\sum_{i=1}^{M-1}w_{n,i}\lVert \hat x_{s,n,i}-x_{n,i}\rVert_2^2}
 {d\sum_{i=1}^{M-1}w_{n,i}}.
$$

在第一阶段，31 帧和 32 帧的样本末组权重分别是 $1/2$ 和 $3/4$。第二阶段的样本末组权重是 $1/4$。真实帧与末尾复制帧共同编码，因此加权发生在 latent 时间组上。

## 3. LoRA 与训练

冻结 DiT 的原始权重、VAE 和 UMT5。DiT 的 attention 投影以及两个 FFN 线性层使用 rank-125 LoRA。对被适配的线性层可以写成 $W_{\mathrm{eff}}=W+\tfrac{\alpha}{r}BA$，其中 LoRA 隐空间秩为 $r=125$。FFN 的 `ffn.0` 和 `ffn.2` 负责同一次 DiT 前向里的通道变换，和 attention 一起决定速度场输出。

两个阶段各自创建 AdamW。阶段二用阶段一最终导出的 LoRA 初始化。每个 rank 处理 4 条视频，8 个 rank 同步 LoRA 梯度，每次更新的全局 batch 为 32。训练在 backward 中使用 DiT gradient checkpointing。Accelerate 的等长分片使第一遍数据的尾批也参与训练，最后一个全局 batch 可能复用前面的样本来补齐。每个优化器步记录的 `bridge_loss` 是所有 rank 和梯度累积批次的样本加权平均值。每 100 步导出的文件只含 LoRA 参数，`training_config.json` 保存该次运行的配置。

## 4. 一步与两步推理

一步从 $u_0=A(b,a)$ 直接预测 $\hat x_0$。RGB 真值在推理时不参与。

$$
\hat x_0=A\bigl(u_0-v_\theta(u_0,1000,c),a\bigr).
$$

两步模式先得到 $\hat x_0$，构造 $(b+\hat x_0)/2$ 作为推理中点，再以 $s=0.5$ 调用同一个端点公式。VAE 解码后裁回最初的 158 帧。首帧在 latent 空间固定，RGB 像素经过 VAE 往返编码。整个 6.58 秒窗口在一次 DiT 调用中共同建模。
