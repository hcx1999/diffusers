# SD3 Medium：第一阶段 A/B 评估结果

**20 条调试、50 条初评、200 条×2 seeds 的正式评估均已完成。队列于 2026-11-17 12:22:30 UTC 结束，当前没有本项目推理任务运行。**

2026-11-18 已重新核验三个阶段的全部图片尺寸及像素 SHA256、manifest、源码快照、配对数量、GPU 竞争检查记录、FP8 原生 trace 和并排图数量。全部通过。
[完整性核验记录](outputs/completion_audit_20261118.json)。仅使用物理 GPU 5，A/B 同时启用 torch.compile。

## 正式结果：200 prompts × 2 seeds

后续三项小规模性能诊断已完成，见 [性能诊断报告](PERFORMANCE_DIAGNOSIS.md)。
固定输入测得约8%–9%加速，历史长尾未复现、原因仍未知；这些结果不替换下方正式统计。

每组 400 个 prompt/seed 样本，各重复 3 次，共 1,200 条计时记录；正式阶段共保存 2,400 张 PNG 和 400 张并排图。每组预热 2 次。

| 指标 | A：FP16 | B：真实 FP8 |
|---|---:|---:|
| CLIPScore mean | 27.914455 | 27.255216 |
| LPIPS 对相同 seed 的 A | 0（自比较） | 0.638618 |
| Latency mean ± std (s), n=1200 | 1.390671 ± 0.006702 | 1.537037 ± 1.480270 |
| Latency median (s) | 1.388970 | 1.391938 |
| Latency p95 (s) | 1.403164 | 1.532839 |
| Speedup：mean(A)/mean(B) | 1 | 0.904774 |
| 峰值 allocated (GiB) | 18.786 | 16.852 |
| 峰值 reserved (GiB) | 20.988 | 18.916 |

FP8 的峰值 allocated 显存减少约 10.29%，但平均生成耗时增加约 10.52%，**本配置没有实现整体推理加速**。
CLIPScore 均值下降约 0.659；配对 LPIPS 约 0.639，表示相对同种子 FP16 图像有明显感知差异，不能单凭它认定所有图像的绝对质量。

FP8 有 10 次耗时超过 5 秒，9 次超过 10 秒；最长 23.584 秒。全部保留，未剔除异常值。长尾原因尚未定位，不能把中位数接近解释为已达成加速。

[正式 CSV](outputs/sd3_formal_guarded_compile_20261116_attempt1/evaluation/summary.csv) · [完整统计](outputs/sd3_formal_guarded_compile_20261116_attempt1/evaluation/summary.json) · [逐样本质量](outputs/sd3_formal_guarded_compile_20261116_attempt1/evaluation/quality.csv) · 
[对比图示例](outputs/sd3_formal_guarded_compile_20261116_attempt1/evaluation/comparisons/parti_0275_seed42.png)

## 三阶段汇总

| 阶段 | prompt/seed 配对数 | 每组计时次数 | Speedup | CLIP A / B | LPIPS |
|---|---:|---:|---:|---:|---:|
| 调试20 | 20 | 60 | 1.0453 | 26.7871 / 26.6199 | 0.6399 |
| 初评50 | 50 | 150 | 1.0638 | 27.4293 / 27.3592 | 0.6177 |
| 正式200×2 | 400 | 1200 | 0.9048 | 27.9145 / 27.2552 | 0.6386 |

阶段使用互不重叠的 prompt 集，不混合统计。初评的轻微加速没有在正式集的平均耗时中保持。

## 验证范围与剩余问题

- SD3 Medium revision、1024×1024、28 steps、guidance=7、FlowMatchEulerDiscreteScheduler、种子 42/2026 均固定；校准集与全部评估集分离。
- 每次计时前后同步 CUDA，排除下载、模型加载、预热、编译、profiler、显式清理和 PNG 保存；完整 pipeline 包含文本编码、去噪和 VAE。
- 每个阶段的原生 trace 都验证 9,520 个 E4M3 `_scaled_mm` 操作直接关联 CUDA compute kernel，且全部位于 28 个 compiled region 内，不是量化模拟。
- 加载后以及每次计时前后均观察到唯一 compute process，所有竞争检查记录为 1。这不是调度器级资源预留，检查点之间的短暂竞争无法绝对排除。
- 正式集每组每个 prompt/seed 的三次重复像素一致；FP8 跨独立进程的逐像素一致性仍未完成复核，不能承诺逐位确定。
- GPU 5 目前空闲，本项目队列已经退出，没有仍在排队的评估。
- FP8 的长尾延迟和相对 FP16 的感知差异仍需后续研究；总体加速目标尚未达成。C/D 仍未定义、未运行。
- 2026-11-18 CPU 回归检查：28 passed。没有修改核心 Pipeline/Scheduler，没有提交或推送代码。

## 历史：早期原始测量与排障留档

# SD3 Medium：实际结果与待完成项

完整 SD3 Medium 已下载并在一张 H100 上完成 A/B 生成与评估。当前 GPU 5 有其他训练任务，
以下耗时为原始观察值，不能当作无竞争环境的正式加速结论。正式测试仍待完成。

模型 revision：`ea42f8cef0f178587cf766dc8129abd379c90671`。分辨率 1024×1024，28 步，guidance=7，
FlowMatchEulerDiscreteScheduler，batch=1，FP16 文本编码器/T5/VAE，FP8 只量化 Transformer。
权重位于项目根目录 `models/sd3-medium`，约 15.505 GB，7 个 LFS 文件 SHA256 均已核对。

## 未编译：20 prompts，1 seed，三次重复（旧计时协议）

| 指标 | A FP16 | B FP8 |
|---|---:|---:|
| CLIPScore mean | 27.008431 | 26.968649 |
| LPIPS 对 A | 0 | 0.636357 |
| Latency mean ± std (s), n=60 | 1.745431 ± 0.004970 | 5.889346 ± 6.361974 |
| Latency p95 (s) | 1.754476 | 5.335824 |
| 原始 ratio-of-means（非正式加速结论） | 1 | 0.296371 |
| 峰值 allocated (MiB) | 19236.621 | 17256.443 |
| 峰值 reserved (MiB) | 21524.000 | 19894.000 |

[完整统计](outputs/sd3_debug_eager/evaluation/summary.json) · [CSV](outputs/sd3_debug_eager/evaluation/summary.csv) · 
[质量指标](outputs/sd3_debug_eager/evaluation/quality.csv) · [对比图示例](outputs/sd3_debug_eager/evaluation/comparisons/parti_0381_seed42.png)

## 两组同时编译：20 prompts，1 seed，三次重复

| 指标 | A FP16 | B FP8 |
|---|---:|---:|
| CLIPScore mean | 27.024557 | 27.775811 |
| LPIPS 对 A | 0 | 0.647197 |
| Latency mean ± std (s), n=60 | 2.820191 ± 0.003396 | 2.234088 ± 0.373880 |
| Latency p95 (s) | 2.824736 | 2.702378 |
| 原始 ratio-of-means（非正式加速结论） | 1 | 1.262346 |
| 峰值 allocated (MiB) | 19236.621 | 17256.443 |
| 峰值 reserved (MiB) | 21492.000 | 19370.000 |

[完整统计](outputs/sd3_debug_compile/evaluation/summary.json) · [CSV](outputs/sd3_debug_compile/evaluation/summary.csv) · 
[质量指标](outputs/sd3_debug_compile/evaluation/quality.csv) · [对比图示例](outputs/sd3_debug_compile/evaluation/comparisons/parti_0381_seed42.png)

## 证据与限制

- 每组每个 prompt/seed 的三次重复在本次运行内像素一致。
- FP16 在原生编译预检查与后续调试之间，首个样本像素一致；FP8 跨进程的该样本像素不一致，尚需在无竞争条件下复核，不能声称 SD3 FP8 跨进程逐位确定。
- 原生编译 trace 的 9,520 个 FP8 `_scaled_mm` 均有直接关联的 CUDA compute kernel，并全部位于同线程的 28 个 Torch-Compiled Region 中。输入类型为 E4M3。
- 新认证根据原生 trace 的 External id 关联 dtype、CPU 操作与 GPU kernel；不会以 Memset 或无关编译区域充当证据。
- `sd3_compile_precheck_gcc` 使用旧自定义探针，其编译性能未验证；新评估器会拒绝该旧 trace。原始文件不删除。
- 旧 eager 调试出现一次约 54.341 秒异常，已包含在全部原始均值和标准差中。GPU 共用已确认；GC 只是曾考虑的假设，异常的具体成因未证实。
- 后续计时在预热和 profiling 之后、计时之前，执行 GC 和 CUDA 同步并记录排除耗时；不再调用会建立大量循环对象的 profiler.events()。
- 当前共享 GPU 上的 1.262× 原始比值不构成真实加速已达标的结论。单样本无保留预检查曾约为 0.976×；不同样本数和占用条件的结果不混合。
- CLIPScore 与 LPIPS 衡量不同方面：当前 FP8 的 CLIPScore 均值未下降，不代表其相对 FP16 的图像细节或构图保持一致。

## 后续自动评估

`run_suite.sh` 会依次重跑调试 20 条、初评 50 条、正式 200 条×2 seeds。每组 2 次预热、每样本 3 次重复。
使用 `QEC_REQUIRE_IDLE_GPU=1`：每个组开始前等待 GPU 5 无 compute process；加载后和每次计时前后检查只有当前进程。
发现竞争则退出码 75，中止该次结果并保存失败记录，队列使用新 attempt 目录重试；其他错误直接停止并记录 failed。
这不是调度器级资源预留，采样间隔内的短暂竞争无法绝对排除；没有使用第二张 GPU，也不停止其他任务。

后台状态：`outputs/suite_guarded_compile_20261116.status`；项目根目录日志：`sd3-suite-guarded.log`。
未完成的 50/200 评估不填入本报告，不提前声称通过。

实际代码变更均位于本研究目录：新增编译配置、工具链安装/锁、原生 trace 关联校验、计时前清理、GPU 竞争检查、排队脚本及对应测试。核心 Pipeline/Scheduler 未修改。
