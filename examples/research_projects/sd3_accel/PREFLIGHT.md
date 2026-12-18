# SD3 Medium Phase 0 / 0.5 预检记录

缓存模型固定在 `ea42f8cef0f178587cf766dc8129abd379c90671`。五组模型组件权重均在缓存中，检查点使用静态 shift 3.0。已按本地调度器生成并核验 28 步的 sigma / timestep 序列和 29 组待测步数与 shift。GPU 实际运行会另存管线使用的序列。[环境清单](environment.json) · [调度清单](outputs/scheduler_inventory.json)

此次划分包含 48 条 sDCI 校准、12 条 MJHQ 冒烟、120 条 MJHQ 验证和 500 条 MJHQ 留出提示词。对照旧项目保留过的划分、实际生成图片和计时清单检查了 ID 和规范化提示词重叠。632 张 MJHQ 参考图复用已核验的本地真图。[数据清单](dataset_manifest.json) · [参考图审计](outputs/preparation/preparation_audit.json)

## 官方接口的 CPU 实证

| 接口 | 本地源码与 CPU 实证 | SD3 Medium GPU 验收 |
|---|---|---|
| SD3 CFG cutoff | Tiny SD3 管线用两条固定提示词生成图像，四步 Transformer 批量从 `[2,2,2,2]` 变为 `[2,2,1,1]`。按明确步索引截断时须传 `cutoff_step_ratio=None`。 | 待测 Eager、预热双形状后的 Compiled 及完整延迟 |
| FirstBlockCache | Tiny SD3 的末块返回空文本状态，官方尾块减法出现 `NoneType - Tensor`。结合本地源码，暂不投入 GPU 编译排障。 | 当前接入路径有可复现的接口缺陷 |
| TaylorSeer | 官方直接 apply 缺少缓存 context。用官方 context 包装后，Tiny SD3 的 5 次 forward 只有 2 次真实 Q 投影，清空缓存后可重跑。直接叠加动态 CFG 时，Tiny BS1 输入对应了旧 BS2 缓存输出。 | 待测 Eager context 方案的跳算、稳定性和绝对端到端延迟 |
| FasterCache | Tiny SD3 使用 BCHW 和正确的 pooled 条件切分配置后出现真实 BS1 计算，清空后可重跑。直接叠加动态 CFG 的 BS1 输入触发批量检查错误。 | 待测 Eager 的实算计数、重复生成和绝对端到端延迟 |

CPU 实证使用小型 FP32 模型或张量。正式 1024² SD3 Medium 的延迟、画质和缓存加速由单张空闲 H100 验证。BS1 / BS2 上限估算在两种实际计时齐备后生成。[两条提示词 CPU 证据](outputs/cpu_fixture_validation.json) · [缓存 CPU 证据](outputs/cpu_interface_evidence.json)

## 执行状态

默认 H100 队列检查物理 GPU 0、1、2。本次按授权固定使用 GPU 7，详见[当前启动日志](outputs/phase0_20261202_gpu7.launch.log)。可用卡出现后先跑原始 FP16 Eager 与 Compiled，再跑限定时长的 BS1/BS2 和接口探针。原始调度减步与 shift 对照依赖这两个阶段的结果，始终使用同卡 28 步 Compiled 对照。
