# SD3 FP8 跨进程稳定性验证（2026-11-18）

项目门槛：每个进程的完整生成平均耗时至少降低5%（Speedup ≥1.05263×），结果：**通过**。这是项目自定门槛，不是课程硬性要求。

单张NVIDIA H100 80GB HBM3（UUID：a99f36c4-757c-90fc-2964-72493f2e0e42），三个独立Python进程串行执行。固定取已有formal清单前100条Prompt，每条seed42、Batch1；三轮各100个A/B配对，共600次计时。校准数据仅用于预热，未混入测试。每轮独立打乱Prompt顺序，随机安排50组AB和50组BA，以配对方式交替测试。

1024×1024、28步、guidance7、同一固定SD3 revision和FlowMatchEuler采样器；两组compile mode=default/fullgraph=False，真实TorchAO FP8只量化Transformer。每组预热2次，再交替预热2次。每次使用新CPU随机生成器。

## 每轮结果

| 进程轮次/PID | FP16 mean(s) | FP8 mean(s) | Speedup | 耗时降低 | FP8更快配对数 | 达标 |
|---|---:|---:|---:|---:|---:|---|
| 1 / 2979356 | 1.388028 | 1.283486 | 1.0815× | 7.53% | 100/100 | 是 |
| 2 / 2989743 | 1.386446 | 1.277418 | 1.0853× | 7.86% | 100/100 | 是 |
| 3 / 2997637 | 1.387463 | 1.280666 | 1.0834× | 7.70% | 100/100 | 是 |

| 轮次/精度 | n | mean ± std(s) | median(s) | p95(s) | max(s) | >5s / >10s / >3×median |
|---|---:|---:|---:|---:|---:|---|
| 1/A | 100 | 1.388028 ± 0.003105 | 1.387948 | 1.393543 | 1.398477 | 0 / 0 / 0 |
| 1/B | 100 | 1.283486 ± 0.012290 | 1.281173 | 1.300817 | 1.376240 | 0 / 0 / 0 |
| 2/A | 100 | 1.386446 ± 0.005515 | 1.385187 | 1.392629 | 1.424930 | 0 / 0 / 0 |
| 2/B | 100 | 1.277418 ± 0.012766 | 1.274671 | 1.296217 | 1.359479 | 0 / 0 / 0 |
| 3/A | 100 | 1.387463 ± 0.003508 | 1.386972 | 1.394013 | 1.406042 | 0 / 0 / 0 |
| 3/B | 100 | 1.280666 ± 0.005362 | 1.279829 | 1.290403 | 1.302160 | 0 / 0 / 0 |

p95使用nearest-rank。所有异常保留在均值中，详细记录在tails.csv；不通过删去慢调用来满足门槛。

## 先后顺序对照

| 轮次 | 配对顺序 | 配对数 | FP16 mean(s) | FP8 mean(s) | 耗时降低 |
|---|---|---:|---:|---:|---:|
| 1 | AB | 50 | 1.387974 | 1.285168 | 7.41% |
| 1 | BA | 50 | 1.388082 | 1.281804 | 7.66% |
| 2 | AB | 50 | 1.386102 | 1.278240 | 7.78% |
| 2 | BA | 50 | 1.386789 | 1.276597 | 7.95% |
| 3 | AB | 50 | 1.386887 | 1.280986 | 7.64% |
| 3 | BA | 50 | 1.388038 | 1.280346 | 7.76% |

## 编译与公平性核验

核验通过：三个独立PID、相同100条Prompt/种子、实际执行顺序与预存schedule一致；源码快照、软件版本、GPU UUID、采样设置一致。每次调用读取已安装编译包装器的get_compiler_config()，与预热前快照及三轮最终快照比较；398项Inductor配置及Dynamo/精度标志一致，计时内Dynamo编译计数无变化。mode/fullgraph的来源是固定backend.py加载代码，运行时另外核对编译包装器与其实际Inductor配置。

FP8每轮340个Linear的权重存储均为E4M3，FP16参考无量化权重。本轮按要求未启用profiler，真实FP8算子的原生CUDA证据沿用先前相同后端的验证；本轮不声称采集了新的kernel trace。GPU调用前后进程检查及1Hz遥测未观察到竞争，检查无法保证捕获所有短暂竞争。

完整生成计时包含文本编码、28步去噪、VAE和PIL返回，计时前后CUDA同步；下载、加载、编译预热、GPU查询、hash、图片保存和日志不计入。两套完整Pipeline同时驻留以支持逐Prompt交替，显存峰值包含两套模型，不能与单模型峰值直接比较。

## 判断范围

这100条固定Prompt上的三个进程均达到平均耗时门槛，可以确认该配置在本轮条件下复现了收益。仍不外推为任意输入、持续在线负载或完整正式集均稳定加速。
历史正式集0.904774×保持原样；本轮无法追溯确定原先长尾原因，也未复测CLIP/LPIPS或开发C/D。
跨进程像素核验（每组100个同Prompt/seed样本的hash完全相同数量）：{'1_vs_2': {'A': 0, 'B': 0}, '1_vs_3': {'A': 0, 'B': 0}, '2_vs_3': {'A': 100, 'B': 100}}。固定种子输入已核对，跨进程逐像素确定性不能默认成立；像素hash对微小数值变化也敏感，图像差异幅度尚未评估。本轮验收结论仅覆盖计时稳定性。

失败/竞争中止的尝试保留数量：0，详情见summary.json。

## 修改文件与运行方式

新增stability.py、stability_protocol.py、stability.sh、summarize_stability.py、tests/test_stability.py、STABILITY_PLAN.md和本报告；更新README入口。核心Pipeline/Scheduler及先前正式结果未修改。
STABILITY_STATUS.md记录等待/最终状态；项目根目录的汇总等待脚本在队列完成后自动执行审计、测试及汇总。GPU6本次使用finish-stability-gpu6-20261118.sh，GPU5队列已取消，GPU5记录未混入本表。

在examples/research_projects/quant_error_compensation目录使用已有env.sh环境，输出目录须为新名称：

```bash
export QEC_GPU_UUID=GPU-a99f36c4-757c-90fc-2964-72493f2e0e42
source env.sh
bash stability.sh outputs/my_new_stability
python summarize_stability.py --input outputs/my_new_stability --report my_stability_report.md
```

本次产物目录：outputs/stability_gpu6_20261118。保存每轮原始records.jsonl、schedule、metadata（包含实际编译配置）、源码快照、GPU遥测，以及汇总latency.csv、round_statistics.csv、order_statistics.csv、tails.csv和summary.json。
