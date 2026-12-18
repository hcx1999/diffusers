# GPU6 SD3 FP16/FP8质量评估

已实际评估100组Prompt/seed配对。使用与稳定性实验相同的100条formal Prompt和seed42，1024×1024、28步、guidance7、compile default/fullgraph=False。所有图片在GPU6上一次配对生成并完整保存，未运行profiler。

| 指标 | A FP16 | B FP8 |
|---|---:|---:|
| CLIPScore mean ± std | 28.379728 ± 4.516110 | 27.590923 ± 4.345739 |
| LPIPS 对同Prompt/seed FP16 | 0（自比较定义） | 0.648657 ± 0.107679 |

配对CLIPScore差值（FP8−FP16）：-0.788805。CLIPScore越高表示图文一致性越强；LPIPS越小表示越接近FP16参考，不能单独衡量绝对美观。

CLIP使用固定ViT-L/14 revision 32bd64288804d66eefd0ccbe215aa642df71cc41和原生图像预处理；文本最多77 tokens，0条被截断。LPIPS使用AlexNet v0.1、原始1024分辨率RGB[-1,1]。模型和checkpoint哈希、指标精度标志保存在evaluation/metadata.json。

新图片与三个既有稳定性轮次逐像素相同的数量（每组满分100）：{'1': {'A': 0, 'B': 0}, '2': {'A': 100, 'B': 100}, '3': {'A': 100, 'B': 100}}。本次指标只对应本次保存的完整图片集；此前600次速度计时和正式400样本结果均未改写。

产物：outputs/quality_gpu6_20261118/evaluation/quality.csv、summary.json、summary.csv和100张带分数的并排图；完整200张原图在outputs/quality_gpu6_20261118/generation/images。

本轮修改：stability.py增加可选--save-all-images；quality_metrics.py复用原evaluate.py的指标计算并校验图片配对；evaluate_quality.py生成质量结果；新增tests/test_quality.py及QUALITY_PLAN.md。核心Pipeline/Scheduler未修改。

```bash
export QEC_GPU_UUID=GPU-a99f36c4-757c-90fc-2964-72493f2e0e42
source env.sh
python stability.py --round 3 --save-all-images --output outputs/my_quality_generation
python evaluate_quality.py --paired-run outputs/my_quality_generation --output outputs/my_quality_evaluation --device cuda
```

补充计时观察：本次逐张保存PNG的质量采集过程中，完整生成计时仍排除写盘，FP16/FP8均值分别为1.397893s / 1.354072s，Speedup 1.032362×，平均耗时降低3.13%，未达5%项目门槛。与此前三轮收益差异的原因尚未定位，不能将额外开销直接归因于写盘。全部200条计时保留，汇总见evaluation/auxiliary_generation_timing.json；之前三轮结果未修改。
