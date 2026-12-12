# PixArt-Sigma 推理加速插件

**DiRotQ PTQ · v0.3.0**　基于 Hugging Face Diffusers 的文生图推理实验

这个插件让同一个 PixArt-Sigma 模型在不同精度和 GPU 配置下生成图片。它在加载模型后替换部分计算模块，保留 Diffusers 的提示词、采样器和解码流程。全程无需重新训练，也无需修改 Diffusers 核心源码。

## 如何选择推理模式

**想尽量保留原图，优先用双卡 FP16。** 在 6 组对照中，它将每张图的平均耗时从 2.293 秒降到 1.314 秒。若更看重响应速度，双卡混合 INT4 加 7 次自注意力复用可降到 1.096 秒，但画面细节会随之改变。

| 推理模式 | A100 数量 | 秒 / 张 | 相对单卡 FP16 的 LPIPS ↓ |
| --- | ---: | ---: | ---: |
| FP16 基线 | 1 | 2.293 | 0.000 |
| 混合 INT4，复用 7 次 | 1 | 1.813 | 0.352 |
| FP16，双卡并行 | 2 | **1.314** | **0.015** |
| 混合 INT4，双卡并行 | 2 | 1.264 | 0.245 |
| 混合 INT4，双卡并行，复用 7 次 | 2 | **1.096** | 0.326 |

固定提示词与种子，1024 × 1024，20 步，CFG 4.5，每次 1 张。基线已融合 QKV 和逐元素算子，并缓存文本投影。表中其余配置均使用 CUDA Graph。LPIPS 越低，越接近单卡 FP16 原图。

![白犬局部对照，从左至右依次为单卡 FP16、双卡 FP16、双卡混合 INT4 加 7 次复用](docs/detail.png)

*左为单卡 FP16，中为双卡 FP16，右为双卡混合 INT4 加 7 次复用。可对照镜框和嘴部毛发。*

> **如何理解 2.09 倍加速**　这是两张 A100 运行最快组合相对一张 A100 运行 FP16 的热推理速度比。收益来自双卡、量化、计算图重放和跨步复用。双卡占用两份 GPU 资源，不能据此推断单位成本或集群吞吐量。

## 安装与首次生成

### 环境与模型

实测环境为 Linux、Python 3.11、PyTorch 2.7.1 + CUDA 12.6、Triton 3.3.1 和 A100 80 GB。双卡通过 NVLink 互联。先在独立环境安装与驱动兼容的 PyTorch 和 Triton，再从 Diffusers 仓库根目录执行以下命令。

```bash
python -m pip install -e .
cd examples/research_projects/dirotq_ptq
python -m pip install . transformers accelerate sentencepiece protobuf pillow
export MODEL="$PWD/work/pixart_sigma"
export OUTPUT="$PWD/results/demo"
python prepare_model.py --directory "$MODEL"
```

[prepare_model.py](prepare_model.py) 下载固定版本的 [PixArt-Sigma-XL-2-1024-MS](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS)。若已有完整模型目录，直接将 `MODEL` 指向它。后续命令均在本实验目录执行。

### 双卡 FP16 与混合 INT4

下面以 0、1 号空闲卡为例。FP16 路线无需量化权重。两个提示词放在同一进程中，便于观察首次图捕获与后续重放的时间差。

```bash
export CUDA_VISIBLE_DEVICES=0,1
python demo_parallel.py --model "$MODEL" --output "$OUTPUT/full" \
  --prompt "A white dog wearing sunglasses" "Winter in a city park"
```

混合 INT4 还需要与 PyTorch 匹配的 Nunchaku CUDA 扩展，实测版本为 `1.1.0+torch2.7`。将 `CHECKPOINT` 指向离线导出的 `auto20.safetensors`。模型、量化权重和 CUDA 扩展都需要单独准备。

```bash
export CHECKPOINT="$PWD/work/auto20.safetensors"
python demo_parallel.py --model "$MODEL" --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT/fast" --reuse \
  --prompt "A white dog wearing sunglasses" "Winter in a city park"
```

[双卡脚本](demo_parallel.py) 按提示词顺序保存 `0.png`、`1.png` 并打印耗时。去掉 `--reuse` 可以保留双卡与混合精度，逐步重算全部自注意力。复用同一输出目录时，同名文件会被覆盖。

### 只有一张卡时

```bash
CUDA_VISIBLE_DEVICES=0 python demo_pixart.py --model "$MODEL" \
  --checkpoint "$CHECKPOINT" --output "$OUTPUT/single"
```

[单卡脚本](demo_pixart.py) 依次生成 `fp16.png`、`auto.png`、`restored.png`。它会逐值核对恢复前后的 FP16 张量，成功后写入 `report.json`。这条命令用于验证切换与恢复，默认不启用跨步复用。

## 插件如何工作

### 离线选层与在线计算

1. **校准。** 先用 128 条提示词运行 FP16 模型，收集 2,560 个去噪状态，每个状态都包含有提示词和无提示词两条分支。用输入统计量识别敏感通道，再用 GPTQ 量化权重。
2. **混合精度。** 28 个前馈网络（FFN）的升维层各有 1,152 个输入通道。保留其中 192 个通道为 FP16，对其余 960 个通道按 64 个一组做 Hadamard 旋转和低比特计算。
3. **组合选层。** 先测量降维层的耗时与去噪误差，再对组合重新打分。用原 14 层方案的验证误差作为上限，本次选出 20 个降维层使用 W4A4，即权重与激活均为 4 位。剩余 8 个保留 FP16。这个误差上限只约束校准集上的噪声预测。
4. **打包。** 离线导出旋转矩阵、通道排列、量化权重和选层结果。在线用 Triton 合并激活旋转、量化和打包，交给 Nunchaku 的 INT4 内核完成矩阵乘法。注意力与 VAE 仍使用浮点计算。

### 推理时的三类优化

| 机制 | 复用或并行的对象 | 对结果的影响 |
| --- | --- | --- |
| 算子融合与文本缓存 | 合并缩放、门控和残差加法。同一提示词的文本投影和跨注意力 K/V 可复用 | 8 组同精度对照的解码张量逐值相等 |
| 双卡 CFG 与 CUDA Graph | 两卡分别预测有条件与无条件噪声，主卡合并。重放计算图可减少逐步调度 | 计算批次改变，输出可能与单卡不同 |
| 跨步自注意力复用 | 20 步中选若干步，沿用上一步自注意力输出，其余计算继续执行 | 属于近似计算，可能改变局部结构 |

`fast_pixart` 在普通执行中缓存文本投影。`ParallelDenoiser` 的计算图重放路径会重新计算文本投影，按需记录“计算自注意力”和“复用自注意力”两张图。7 次复用的步号为 4、6、8、10、12、14、16，从 0 计数。

### 在已有管线中切换

```python
from dirotq_plugin import PreparedPlugin, fast_pixart, quantized

pipe.transformer.fuse_qkv_projections()
pipe.transformer.eval()
adapter = PreparedPlugin(pipe, "work/auto20.safetensors")
with quantized(pipe, adapter), fast_pixart(pipe):
    image = pipe(prompt, height=1024, width=1024,
                 num_inference_steps=20, guidance_scale=4.5).images[0]
```

以上示例假设 `pipe` 已在当前 GPU 上以 FP16 加载。退出作用域后自动恢复原始 FFN。连续生成时保留 `adapter`，每次生成单独进入 `fast_pixart`，以免跨提示词沿用缓存。

## 延迟、吞吐与显存

### 同一批提示词上，各种优化能省多少时间

[6 组实测数据](docs/performance.csv) 使用相同提示词、种子与采样参数。每个配置先预热一轮，再轮换运行顺序。计时从管线调用开始，到 GPU 完成 VAE 解码为止，包含文本编码、去噪和卡间通信，排除模型加载、图捕获预热、评分及 PNG 写盘。

![五种推理配置平均耗时，单卡 FP16 为 2.293 秒，双卡混合 INT4 复用 7 次为 1.096 秒](docs/latency.svg)

*图中两条深蓝色柱为 FP16，绿色柱为混合 INT4。双卡配置均使用 CUDA Graph。各组使用相同输入，不同进程中的基线时间略有波动。*

- **双卡收益。** 在同一组混合 INT4 测试中，单卡为 2.156 秒，拆分 CFG 后为 1.581 秒，加入 CUDA Graph 后为 1.271 秒。单卡单独加入 CUDA Graph 只从 2.141 秒降到 2.133 秒。
- **注意力内核。** SageAttention 1.0.6 需要把每个头从 72 维补至 96 维。在 A100 上，耗时从 2.151 秒增至 2.544 秒，因此默认保留原有注意力内核。
- **首次调用。** 独立安装包演示中，双卡 FP16 首张约 3.99 秒，最快配置首张约 4.23 秒。一次只生成一张时，图捕获开销可能抵消收益。

### 单卡部署的取舍

[单卡测量汇总](docs/validation.json) 中，每个尺寸、批量组合预热一次，再交换顺序各计时两次。下表只比较 FP16 与混合 INT4，未开启跨步复用。

| 尺寸 | 每批图片数 | FP16 秒 / 批 | INT4 秒 / 批 | 耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| 512 × 512 | 1 | 0.657 | 0.725 | 增加 10.3% |
| 768 × 768 | 1 | 1.242 | 1.195 | 减少 3.8% |
| 1024 × 1024 | 1 | 2.419 | 2.294 | 减少 5.2% |
| 1024 × 1024 | 8 | 18.606 | 17.594 | 减少 5.4% |

`PreparedPlugin` 首次准备约 0.62 秒，再次启用的中位数约 0.50 毫秒。保留 FP16 备份时，峰值显存比基线多约 175 MiB。调用 `deploy` 释放备份后，峰值比基线少约 311 MiB，恢复 FP16 需要重新加载模型。

## 画质与细节验证

### 500 组新提示词上的量化结果

从 MJHQ 提示词中选取 10 类，每类 50 条。剔除校准、早期评测和选层验证用过的提示词。6 张 A100 分摊工作，每一对图片由同一张卡、同一随机种子生成，共 1,000 张。这里比较常规单卡 FP16 与导出的混合 INT4，**没有启用双卡或跨步复用**。

| 指标 | FP16 | 混合 INT4 | 配对结果 |
| --- | ---: | ---: | --- |
| 秒 / 张 | 2.433 | 2.302 | 平均节省 130.8 毫秒（5.37%） |
| CLIP 图文匹配 ↑ | 29.515 | 29.242 | 平均下降 0.272 分 |
| 相对 FP16 的 LPIPS ↓ | 0 | 0.219 | 95% 区间为 0.211 至 0.226 |

CLIP 使用 ViT-L/14 的图文余弦相似度，将负值截到 0 后乘 100。按类别分层，对配对样本做 10,000 次有放回重采样。CLIP 平均差值（量化版减 FP16）的 95% 置信区间为 **[-0.392, -0.157]**。这批样本的平均图文匹配度有小幅下降。

![500 组配对 CLIP 差值从小到大排列，131 组下降超过 1 分](docs/clip-delta.svg)

### 清晰度应该怎么看

500 组中，398 组的 Tenengrad 边缘强度下降。按配对比值的几何平均计算，边缘强度降低 8.1%，拉普拉斯方差却升高 18.2%。轮廓变弱与细碎纹理增多可以同时出现，构图变化也会影响两项指标。

LPIPS 用 AlexNet 比较两张图片的感知差异。它可以说明图像偏离了多少，但不能直接判断哪张更好。项目尚未完成人工盲评或 FID 评测。首页的 6 组样例用于检查延迟与输出变化，不能据此承诺画质无损。

## 从校准到导出

已有适配当前模型的 `auto20.safetensors` 时，可以跳过这一节。完整离线流程需要一张空闲 CUDA 卡、外部 DiRotQ 源码、Nunchaku 和指标模型。下面的 Bash 命令接续安装步骤，在本实验目录执行。每次复现使用新的运行目录。

### 准备固定版本与评测数据

```bash
export CUDA_VISIBLE_DEVICES=0
export RUN="$PWD/results/run_01"
export CHECKPOINT="$PWD/work/auto20.safetensors"
python -m pip install pyyaml scipy beautifulsoup4 ftfy lpips pytest
git clone https://github.com/sayehsharify/DiRotQ work/DiRotQ
git -C work/DiRotQ checkout 0480cc4a498f6664ce7ddaf5a3154f3ac7ff2321
python prepare_metrics.py --directory "$(dirname "$MODEL")/metric_models" \
  --staging "$PWD/work/metric_download"
python screening_plan.py --output "$RUN/plan.json"
```

使用与 PyTorch 版本匹配的 torchvision。若 `work/DiRotQ` 已存在，检查固定提交和工作区状态即可。`reference.py` 会检查版本与本地修改。如需调用作者工具，请单独启动进程，避免同名模块冲突。

### 收集统计量、选层并导出

```bash
export TEACHER="$RUN/teacher128.pt"
python run_screening.py --mode calibrate --plan "$RUN/plan.json" \
  --model "$MODEL" --teacher-cache "$TEACHER" --output "$RUN/calibrate"

common=(--model "$MODEL" --calibration "$RUN/calibrate"
        --teacher-cache "$TEACHER")
python benchmark_rotation.py "${common[@]}" --output "$RUN/rotation.json"
python benchmark_ff_down.py "${common[@]}" --output "$RUN/ff_down.json"
python benchmark_ff_selective.py "${common[@]}" --output "$RUN/ff_selective.json"
python select_ff_layers.py "${common[@]}" --output "$RUN/auto_select.json"
python refine_ff_layers.py "${common[@]}" --output "$RUN/auto_refine.json"
python export_pixart.py "${common[@]}" --selection "$RUN/auto_refine.json" \
  --output "$CHECKPOINT"
```

保留上述文件名与相对位置。旋转脚本会在教师缓存旁生成 `rotation_hessians_128_v1.pt`。选层脚本读取同目录中的降维层评测和 14 层基线。导出器检查方案、源文件摘要和基础 FFN 权重，写出约 181 MB 的部署文件。

本次 A100 实验中，收集教师状态用时 312 秒，PCA 与 GPTQ 校准用时 4,318 秒。以上两项未包含后续选层与导出。教师缓存约 13 GB，请提前准备存储空间。

## 代码导航与复核

### 从哪个文件开始读

| 目标 | 入口 | 重点 |
| --- | --- | --- |
| 运行演示 | [单卡](demo_pixart.py) · [双卡](demo_parallel.py) | 加载模型、指定种子、保存图像 |
| 管理权重 | [pixart.py](dirotq_plugin/pixart.py) | 校验、替换、恢复和释放备份 |
| 了解量化实现 | [_cuda.py](dirotq_plugin/_cuda.py) · [gptq_codes.py](gptq_codes.py) | 通道排列、零点修正、INT4 打包 |
| 查看推理加速 | [并行](dirotq_plugin/parallel.py) · [融合](dirotq_plugin/_modulation.py) · [文本缓存](dirotq_plugin/text_cache.py) | 拆分 CFG、图捕获、缓存有效期 |
| 检查选层依据 | [初选](select_ff_layers.py) · [组合搜索](refine_ff_layers.py) | 层耗时、噪声误差与验证集 |
| 验证端到端结果 | [计时](benchmark_fast_inference.py) · [评分](score_fast_inference.py) | 配对顺序、设备同步、RGB 哈希 |
| 检查大样本验证 | [生成](benchmark_plugin_holdout.py) · [汇总](summarize_plugin_validation.py) | 提示词去重、分片与置信区间 |

### 测试与使用边界

```bash
python -m pytest -q --confcutdir=. tests
```

- **参考路径。** [runtime.py](dirotq_plugin/runtime.py) 用浮点矩阵乘法模拟量化，便于和原作者实现核对。`save_transformer` 与 `load_transformer` 使用格式 2，保留非持久缓冲区的原始精度。此类检查点和原生 INT4 插件权重不能互换。
- **工程验证。** 早期测试用 4 条校准提示词和 2 条测试提示词，作者实现、插件与重载版本在 40 个去噪步骤上逐值一致。CPU 环境会跳过依赖原生 CUDA 后端的测试。用演示脚本在目标卡上复核最终图片。
- **运行约束。** 双卡模型须使用相同权重。每次进入 `runner.active()` 只生成一批，生成过程中保持文本不变。设备、精度、模型或输入形状改变后重建 runner。不要并发修改同一管线，或在量化生效时移动、保存模型。
- **范围。** 当前实现针对 PixArt-Sigma XL 的 28 个 Transformer 块。其他 DiT 架构、LoRA、CPU 卸载和训练场景尚未验证。更多接口示例见 [PLUGIN.md](PLUGIN.md)。

### 来源与发布

本项目参考 [DiRotQ 论文](https://arxiv.org/abs/2605.16732) 和 [作者实现](https://github.com/sayehsharify/DiRotQ)。本页数据来自本项目的 PixArt-Sigma 迁移实验。Diffusers 代码基于 `2e09bbcf`，基础模型版本为 `e102b359`。版本信息可在 [模型准备脚本](prepare_model.py) 与 [外部代码适配器](reference.py) 核对。

运行目录 `work/` 与 `results/` 默认由 Git 忽略。`docs/` 保留本文使用的插图与数据摘要。作者代码固定版本中未见独立许可文件。对外分发前需核对代码、模型和图片的许可，并由人工审核拟提交的文字与代码。
