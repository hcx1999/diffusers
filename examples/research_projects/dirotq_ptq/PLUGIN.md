# PixArt-Sigma 可切换的 INT4 插件

把校准、选层和权重打包放在离线阶段。推理时只加载一个 safetensors 文件，在同一个 Diffusers 管线里切换精度。退出作用域会恢复原始 FFN，出图抛出异常时也会恢复。

```python
from dirotq_plugin import quantized

# pipe 是已加载到当前 CUDA 设备的 FP16 PixArt-Sigma 管线。
with quantized(pipe, "auto20.safetensors") as layers:
    image = pipe("A red panda reading a book", height=1024, width=1024,
                 num_inference_steps=20, guidance_scale=4.5).images[0]
```

连续出图时把循环放进同一个 `with`，避免逐图加载、校验权重。也可用 `quantize(pipe, checkpoint)` 和 `restore(pipe)` 手动切换。启用期间请勿移动、保存或并发修改同一模型。

## 演示

在本目录执行 `python -m pip install .` 可安装运行包。实测环境为 Linux、Python 3.11、PyTorch 2.7.1+cu126、A100、Triton 和 Nunchaku 1.1.0+torch2.7。CUDA 后端须单独配置。演示脚本还需要 Transformers、SentencePiece、Accelerate、Pillow 及本地 PixArt-Sigma-XL-2-1024-MS 权重。

```bash
python demo_pixart.py --model "$MODEL" --checkpoint "$CHECKPOINT" --output "$OUTPUT"
```

脚本在三次生成中都启用 FP16 QKV 融合。输出 `fp16.png`、`auto.png`、`restored.png` 和 `report.json`。恢复前后 FP16 输出张量必须逐值相等。用 `--prompt` 和 `--seed` 指定样本。

本次验证见 [本地报告](results/screening_20261212/plugin_demo/report.json)。同一提示词和种子下，插件输出的 RGB 哈希与 [上轮记录](results/screening_20261212/native_benchmark/auto_eval_0.json) 第一条的 auto 一致。单例验证只检查迁移和恢复。上轮 40 组实验的 5.45% 耗时降幅未在本次重新测量。

## 离线导出

已有校准产物、作者代码及搜索结果时，从实验源码目录运行下列命令。普通推理无需这些依赖。

```bash
python export_pixart.py --model "$MODEL" --selection "$SEARCH/auto_refine.json" \
  --calibration "$RUN/calibrate" --teacher-cache "$CACHE/teacher128.pt" \
  --reference "$REFERENCE" --output "$CHECKPOINT"
```

- 导出沿用原实验的 `prepare`。校准目录的上级需有 `plan.json`，缓存目录需有 `rotation_hessians_128_v1.pt`。
- 插件检查基础 FFN 权重摘要和张量布局。28 个升维层使用混合精度，保留 192 个高精度通道。搜索选出的 20 个降维层使用 W4A4，其他 8 个保留 FP16。仅验证了 1024×1024、batch 1、20 步的单卡推理。
- 为了可逆切换，原始权重常驻显存。此版本只供研究演示。对外分发前需审核文字、代码和权重许可。

## 0.2 版实验接口

适用于单卡、冻结的 PixArt-Sigma XL FP16 管线。先调用一次 `pipe.transformer.fuse_qkv_projections()`，再调用 `pipe.transformer.eval()`。下面两条路径都能使用相同的融合算子和文本缓存。

```python
from dirotq_plugin import PreparedPlugin, fast_pixart, quantized

settings = dict(height=1024, width=1024, num_inference_steps=20, guidance_scale=4.5, clean_caption=False)
with fast_pixart(pipe):
    fp16 = pipe(prompt, **settings).images[0]

adapter = PreparedPlugin(pipe, "auto20.safetensors")
with quantized(pipe, adapter), fast_pixart(pipe):
    int4 = pipe(prompt, **settings).images[0]
```

- 每次生成单独进入一次 `fast_pixart`。它合并逐元素乘加，复用相同文本的投影和跨注意力 K/V，退出后释放缓存。请用普通推理模式，`torch.inference_mode()` 创建的输入会绕过文本缓存。不可在作用域内替换权重或改变精度。
- `PreparedPlugin` 首次校验与加载约 0.62 秒。之后切换检查模块身份、参数地址及版本。适配器保留 GPU 权重，只能用于同一个未变更的模型。禁止通过 `.data` 或外部操作修改权重。更新权重后重新准备。
- 专用部署可在未启用量化时调用 `deploy(pipe, adapter)`，随后单独使用 `fast_pixart(pipe)`。此操作丢弃该实例的 FP16 备份，恢复需要重新加载基础模型。默认 `quantized` 仍可恢复。
- 低分辨率先实测。512×512 的两组热运行中，单独量化增加了约 10% 的耗时。

### 复测范围

[本轮数据](results/screening_20261212/parallel_500_v1/summary.json) 和 [图表](results/screening_20261212/parallel_500_v1/comparison.pdf) 分开报告三类实验。均以 A100 热运行计时，含文本编码、20 步去噪和 VAE 解码，排除加载、评分与图片写盘。

1. `benchmark_plugin_holdout.py` 在 6 张卡上各自配对运行，10 类各 50 个新提示词。FP16 与原量化方案同种子，交替顺序。CLIP 为图文嵌入余弦相似度取非负后乘 100。按类别分层的配对 bootstrap 重采样 10000 次。LPIPS 衡量相对 FP16 的视觉差异。未进行人工盲评。
2. `benchmark_plugin_shapes.py` 固定实际像素尺寸，每档 1 轮预热、2 轮交换顺序计时。仅比较常规 FP16 和原量化方案。
3. `benchmark_plugin_runtime.py` 和 `benchmark_plugin_ablation.py` 分别测量部署开销与对照组。后者在 8 条已有提示词上轮换四种执行顺序，对同一精度启用优化前后的解码张量做精确比较。500 组质量实验未重新运行融合版本。

在实验目录运行 `python summarize_plugin_validation.py results/screening_20261212/parallel_500_v1` 可重新汇总。

## 0.3 版双卡 CFG

在 2 张空闲的 A100 上运行 `demo_parallel.py`。第 1 张卡负责文本编码、条件预测、调度和图像解码。第 2 张只载入 Transformer，负责无条件预测。每个时间步交换输入与预测。模型和 CUDA Graph 常驻同一个进程，连续运行才会摊薄首次开销。

```bash
python demo_parallel.py --model "$MODEL" --output "$OUTPUT/full" \
  --prompt "A white dog wearing sunglasses" "Winter in a city park"
python demo_parallel.py --model "$MODEL" --checkpoint "$CHECKPOINT" --reuse \
  --output "$OUTPUT/fast" --prompt "A white dog wearing sunglasses" "Winter in a city park"
```

通过 `CUDA_VISIBLE_DEVICES` 指定两张卡。第一条走 FP16，第二条用 auto20.safetensors 并在从 0 开始的第 4、6、8、10、12、14、16 步复用上一步自注意力结果。去掉 `--reuse` 可以单独使用混合 INT4。只在 1024×1024、batch 1、20 步、CFG 4.5、A100 NVLink 上验证。此脚本不需要 SageAttention。低精度注意力实验单独使用 SageAttention 1.0.6，将 72 维补齐到 96 维。

`ParallelDenoiser` 在每次生成时使用一个 `with runner.active()`。一次作用域只调用一次管线。两份模型应使用完全相同的权重，先融合 QKV 并进入 eval 模式。图捕获后固定模型、设备、输入形状和精度。调整其中任一项前，销毁旧 runner 并重新创建。不要同时调用同一管线或在去噪中途修改文本。

本轮 [耗时与画质记录](results/screening_20261212/fast_inference_v3/performance.csv) 使用前次清晰度对照里的 6 个提示词和种子。各实验先预热一轮，轮换执行顺序，计时覆盖提示词到解码后的 GPU 图像，含通信，不含加载、热身、PNG 编码和评分。两卡热延迟更低，资源消耗应按两张卡计算。LPIPS 仅表示与指定参考图的差异，样本量不足以论证总体清晰度。

[白犬局部图](results/screening_20261212/fast_inference_v3/detail.png) 从左至右为单卡 FP16、双卡 FP16 加图执行、双卡混合 INT4 加图执行并复用 7 次自注意力。均裁自 1024×1024 原图的同一位置。
