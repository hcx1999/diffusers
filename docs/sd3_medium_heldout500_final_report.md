# SD3 Medium 免训练推理加速

北京大学《生成模型基础》课程大作业 · 500 条 MJHQ 留出测试结题报告

## 摘要

本项目检验了一个问题：在冻结 SD3 Medium 权重、保持 FP16 和完整 CFG 的条件下，能否通过跳过部分 Transformer block，以与直接减步相近的时间保留更多生成质量？我们借鉴 FirstBlockCache（FBC），将首块和后续块分别静态编译，并用 Python 中的残差判据决定是否执行后续块。在单张 H100 上，对六个冻结配置使用 500 条独立 MJHQ 提示词进行统一评测，每组每条提示词计时两次。

**主方案 FBC 0.06 平均耗时 780.7 ms，相对 Eager 和 Compiled 28 步基线分别加速 2.209× 和 1.784×。** 与同批 14 步直减相比，它平均快 14.2 ms，HPSv2.1 高 0.00393，配对 95% 置信区间为 `[+0.00197, +0.00582]`。速度方案 FBC 0.08 平均耗时 698.4 ms，相对 Compiled 为 1.994×，HPS 比 12 步直减高 0.00565。两组相对直减均降低了平均延迟和 LPIPS，同时提高了 P95 延迟。相对完整的 Compiled 28 步基线，两组 HPS 分别下降 3.83% 和 5.65%。 [最终汇总 CSV](../examples/research_projects/sd3_accel/outputs/heldout500_final/summary.csv) · [配对统计](../examples/research_projects/sd3_accel/outputs/heldout500_final/paired_bootstrap.json)

## 1. 研究问题与方法选择

SD3 使用整流流模型和联合处理文本、图像特征的多模态 Transformer。缩短去噪时间表可以直接减少模型调用，但在已有验证中，直减到 10 步和 8 步时，HPS 分别比 28 步下降约 6.85% 和 9.20%。此前 SD3 FP8 的跨进程稳定性实验约有 1.083× 加速。本轮转向 FP16 的免训练加速，在相近端到端延迟下比较两种计算分配方式：让较少的去噪步骤完整执行 Transformer，或者保留较多的时间步，在部分步骤复用中间特征。 [SD3 论文](https://proceedings.mlr.press/v235/esser24a.html) · [直减与 shift 对照](../examples/research_projects/sd3_accel/outputs/phase1_stock_20261202_gpu7_queued_attempt8/step_shift_baselines.csv)

本项目沿用 FBC 的首块残差判据，工程改动集中在 SD3 的分块静态编译和缓存状态管理。整模型编译与官方缓存钩子的早期组合触及重编译上限。两条提示词的探针中，20 步、阈值 0.06 的 Eager 缓存和分块编译缓存平均都命中 7 次，端到端耗时分别为 940.9 ms 和 780.1 ms。分块版加 CFG 截断的最快 Smoke 配置达到 595.4 ms，但 HPS 下降 9.43%，因此两个最终 FBC 配置均保留完整 CFG。阈值 0.06 和 0.08 在看过 120 条验证结果后冻结。 [Diffusers 缓存文档](https://huggingface.co/docs/diffusers/main/optimization/cache) · [探针记录](../examples/research_projects/sd3_accel/outputs/fbc_rescue_gpu4_static/RESCUE_PROBE.md) · [验证阶段报告](sd3_medium_first_block_cache_report.md)

## 2. 分块静态 FirstBlockCache

SD3 Medium 的 Transformer 共 24 个 joint block。首块图执行时间与文本嵌入、图像位置嵌入和第一个 joint block。后续块图执行其余 23 个 block。两个图分别使用 `torch.compile(mode="default", fullgraph=True, dynamic=False)`。Python 外层处理缓存判定，保持动态分支与张量图分离。 [分块实现](../examples/research_projects/sd3_accel/fbc_rescue.py)

令 $x_t$ 和 $h_t$ 分别为第 $t$ 步首块的图像隐藏状态输入和输出，$r_t=h_t-x_t$ 为首块残差。记 $j$ 为最近一次执行全部后续块的步骤，$z_j$ 为该步最后一个 block 的真实输出。首块相对残差变化为

$$
e_t=\frac{\operatorname{mean}(|r_t-r_j|)}{\max\bigl(\operatorname{mean}(|r_j|),10^{-8}\bigr)}.
$$

已有缓存且 $e_t\le\tau$ 时，使用 $\hat z_t=h_t+(z_j-h_j)$ 近似本步的最后一个 block 输出，跳过后续 23 个 block。缓存未命中时执行后续块，并用当前的 $r_t$ 与 $z_t-h_t$ 更新缓存。每张图片从空缓存开始，批形状发生变化时清除旧状态。本轮两组 FBC 每图仍调用 Transformer 20 次，每一步都执行首块、输出归一化、投影及调度更新。 **算法省下的是每次命中时的 23 个真实 block 前向。** [分块实现](../examples/research_projects/sd3_accel/fbc_rescue.py) · [逐次调用日志](../examples/research_projects/sd3_accel/outputs/heldout500_final/calls.jsonl)

## 3. 留出测试协议

| 项目 | 设置 |
|---|---|
| 模型 | `stabilityai/stable-diffusion-3-medium-diffusers`，revision `ea42f8cef0f178587cf766dc8129abd379c90671` |
| 环境 | 物理 GPU 4，NVIDIA H100 80GB HBM3。PyTorch `2.9.1+cu126`，Diffusers `0.42.0.dev0` |
| 生成设置 | FP16，1024×1024，单图 batch size 1，CFG 7.0，seed 42，`FlowMatchEulerDiscreteScheduler` |
| 数据划分 | Smoke 12 条、Validation 120 条、留出 500 条。留出提示词与 Smoke、校准、Validation 对应的 ID 和归一化文本均无重叠 |
| 冻结对照 | Eager 28 步和 Compiled 28 步使用 shift 3。20 步 FBC 两组使用 shift 4。14 步和 12 步直减使用 shift 3 |
| 测速 | 每组预热 3 次，每条提示词完整测两轮，每轮独立打乱六组顺序。用 CUDA 同步界定完整 Pipeline 时间 |
| 计时边界 | 包含文本编码、去噪和 VAE 解码至返回图像。模型载入、编译预热、写盘和评分在计时区间外 |

两种加速比均使用本轮同卡实测的 28 步均值。Eager 分母为 1724.93 ms，Compiled 分母为 1392.99 ms。每个配置的 1,000 次计时用于延迟统计。每条提示词取第一轮生成图用于评分，两轮图像哈希均一致。共享盘写入变慢后，任务在同一张卡上重新预热并从保存的检查点续跑，前后共保留 3,276 和 2,724 次有效计时。6,000 次计时中，编译计数增量为零，最长耗时 1857.3 ms，全部样本纳入汇总。 [冻结配置](../examples/research_projects/sd3_accel/outputs/heldout500_final/frozen_configs.json) · [硬件环境](../examples/research_projects/sd3_accel/outputs/heldout500_final/environment.json) · [延迟审计](../examples/research_projects/sd3_accel/outputs/heldout500_final/latency_audit.json)

画质使用 HPSv2.1 衡量偏好模型的得分，使用 CLIPScore 衡量文本与图像一致性。本实验的 CLIPScore 采用 `CLIP ViT-L/14`，计算 $\max(100\cos(i,t),0)$。LPIPS 使用 AlexNet v0.1 度量每张图与同提示词、同种子 Compiled 28 步参考的感知距离。Subset FID 在同一批 500 张 MJHQ 参考图上使用 2048 维 Inception 特征计算。MJHQ 参考图来自 Midjourney 生成样本，FID 在此衡量与该参考分布的距离。 [HPS v2 论文](https://arxiv.org/abs/2306.09341) · [CLIPScore 论文](https://aclanthology.org/2021.emnlp-main.595/) · [LPIPS 论文](https://arxiv.org/abs/1801.03924) · [FID 论文](https://proceedings.neurips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html) · [MJHQ-30K 数据卡](https://huggingface.co/datasets/playgroundai/MJHQ-30K) · [评分元数据](../examples/research_projects/sd3_accel/outputs/heldout500_final/quality_metadata.json)

## 4. 最终结果

| 配置 | Mean / Median / P95（ms） | 加速 vs Eager / Compiled | HPSv2.1 ↑ | HPS 变化¹ | CLIPScore ↑ | Subset FID ↓ | LPIPS ↓ | 平均命中/图 | 峰值显存（GiB） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FBC 0.08，20 步 | 698.42 / 703.44 / 742.78 | 2.470× / 1.994× | 0.27130 | −5.65% | 27.909 | 97.07 | 0.3972 | 9.18 | 18.83 |
| 12 步直减 | 711.76 / 710.94 / 720.61 | 2.423× / 1.957× | 0.26565 | −7.62% | 27.980 | 98.46 | 0.5490 | 0.00 | 18.79 |
| **FBC 0.06，20 步** | **780.70 / 782.77 / 827.92** | **2.209× / 1.784×** | **0.27653** | **−3.83%** | **27.955** | **96.26** | **0.2858** | **7.11** | **18.83** |
| 14 步直减 | 794.91 / 794.07 / 803.63 | 2.170× / 1.752× | 0.27260 | −5.20% | 27.978 | 98.30 | 0.5103 | 0.00 | 18.79 |
| Compiled 28 步 | 1392.99 / 1392.43 / 1402.34 | 1.238× / 1.000× | 0.28755 | 0.00% | 28.183 | 97.38 | 0.0000 | 0.00 | 18.79 |
| Eager 28 步 | 1724.93 / 1724.03 / 1735.11 | 1.000× / 0.808× | 0.28781 | +0.09% | 28.062 | 96.72 | 0.0681 | 0.00 | 18.79 |

¹ HPS 变化以 Compiled 28 步为参照。峰值显存取生成期间的 CUDA 峰值分配量。 [汇总 CSV](../examples/research_projects/sd3_accel/outputs/heldout500_final/summary.csv)

### 相近耗时下的配对检验

对提示词做 3,000 次配对 Bootstrap。每次重采样连同该提示词的所有方法、两轮计时以及画质评分一起抽取。下表的差值为 FBC 减去对应直减对照，括号内为 95% 百分位置信区间。 [Bootstrap 明细](../examples/research_projects/sd3_accel/outputs/heldout500_final/paired_bootstrap.json)

| 指标 | FBC 0.06 vs 14 步直减 | FBC 0.08 vs 12 步直减 |
|---|---:|---:|
| 平均延迟差（ms） | −14.21 `[−16.90, −11.35]` | −13.33 `[−15.28, −11.35]` |
| P95 延迟差（ms） | +24.29 `[+23.01, +26.56]` | +22.18 `[+18.59, +25.49]` |
| HPSv2.1 差 | +0.00393 `[+0.00197, +0.00582]` | +0.00565 `[+0.00342, +0.00784]` |
| CLIPScore 差 | −0.0228 `[−0.2472, +0.2068]` | −0.0701 `[−0.3191, +0.1655]` |
| LPIPS 差 | −0.2244 `[−0.2333, −0.2155]` | −0.1518 `[−0.1622, −0.1411]` |

两组都有平均延迟、HPS 和 LPIPS 的同向改善。CLIPScore 的两个区间均跨零。沿用验证阶段的 −0.3 CLIPScore 容忍线，0.06 的区间下界符合要求，0.08 的区间下界略低于该线。两组的 P95 均更高，说明平均延迟优势在尾部反转。Subset FID 的两组差值分别为 −2.04 和 −1.39，作为固定 500 图参考集的描述性结果。 [Bootstrap 明细](../examples/research_projects/sd3_accel/outputs/heldout500_final/paired_bootstrap.json) · [汇总 CSV](../examples/research_projects/sd3_accel/outputs/heldout500_final/summary.csv)

### 实际计算量与速度来源

同样执行 28 步时，开启编译使平均延迟从 1724.93 ms 降到 1392.99 ms，独立带来 1.238× 加速。相对一个完整执行 480 次 block 前向的 20 步过程，0.06 和 0.08 分别只执行平均 316.56 和 268.91 次，减少约 34.1% 和 44.0%。14 步与 12 步直减分别执行 336 和 288 次。在冻结的匹配配置里，FBC 在实际 block 执行更少的情况下保留了 20 次调度更新。对照步数和 shift 也有差异，因此配对结果衡量的是完整推理配置的收益。 [汇总 CSV](../examples/research_projects/sd3_accel/outputs/heldout500_final/summary.csv) · [逐次调用日志](../examples/research_projects/sd3_accel/outputs/heldout500_final/calls.jsonl)

## 5. 速度与质量图像

![HPSv2.1 与 LPIPS 的速度–质量 Pareto 前沿](../examples/research_projects/sd3_accel/outputs/heldout500_final/pareto_frontier.png)

**图 1.** 横轴为平均端到端延迟。两条点线分别连接 0.06 与 14 步直减、0.08 与 12 步直减。FBC 两点在 HPS 和 LPIPS 子图中都比各自对照具有更低的均值延迟与更优的对应指标。P95 的权衡见第 4 节的配对表。 [高清原图](../examples/research_projects/sd3_accel/outputs/heldout500_final/pareto_frontier.png)

![六类 MJHQ 提示词的五列同种子生成图](../examples/research_projects/sd3_accel/outputs/heldout500_final/qualitative_grid.png)

**图 2.** 五列依次为 Compiled 28 步、14 步直减、FBC 0.06、12 步直减、FBC 0.08。采用冻结的选图规则，对 0.06 相对 14 步的 HPS 增益与 LPIPS 降幅求百分位秩之和，优先选两项改善的样本，并保留六种不同题材。图中展示的是按优势选择的案例，总体表现以上面的 500 条汇总与配对统计为准。 [高清原图](../examples/research_projects/sd3_accel/outputs/heldout500_final/qualitative_grid.png) · [选图记录](../examples/research_projects/sd3_accel/outputs/heldout500_final/qualitative_selection.json)

## 6. 结论、局限与复现

本项目在同一张 H100 上观察到，保留 20 步时间表并按首块残差跳过后续块，可以在相近平均耗时下获得比 14 步和 12 步直减更高的 HPS。**0.06 适合作为主结果，0.08 体现接近 2× Compiled 加速的速度档。** 相对 28 步 Compiled，两组 HPS 分别下降 3.83% 和 5.65%，均超过原设 2.5% 的 HPS 降幅上限。相比各自直减对照，两组的 P95 也更高。实验覆盖单卡、单图生成和单种子，HPS 是自动偏好模型输出，Subset FID 差值作为描述性结果。

从 Diffusers 仓库根目录运行以下命令。运行脚本复用项目虚拟环境和本地缓存，可将 GPU 索引换成另一张空闲 H100。输出目录需选新路径。 [运行说明](../examples/research_projects/sd3_accel/README.md)

```bash
cd examples/research_projects/sd3_accel
SD3_ACCEL_GPU="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)" \
  bash run_heldout500.sh outputs/heldout500_replay
```

评测及导出脚本、全部计时、逐图评分和生成图归档均已保存。图像与计时检查点由原目录和续跑归档共同覆盖，完整计时可直接读取 `calls.jsonl`。 [评测脚本](../examples/research_projects/sd3_accel/heldout500.py) · [导出脚本](../examples/research_projects/sd3_accel/heldout500_report.py) · [原始计时](../examples/research_projects/sd3_accel/outputs/heldout500_final/calls.jsonl) · [逐图评分](../examples/research_projects/sd3_accel/outputs/heldout500_final/quality.csv) · [归档索引](../examples/research_projects/sd3_accel/outputs/heldout500_final/checkpoint_archive.json)
