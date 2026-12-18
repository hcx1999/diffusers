# 低精度扩散采样误差补偿：第一阶段

这是课程《生成模型基础》的独立实验目录。只实现 A（FP16）和 B（真实 FP8），
C/D 调用会明确抛出 `NotImplementedError`。不修改 Diffusers Pipeline 或 Scheduler 源码。
本文档及代码为待人工审阅的草稿，尚未提交或发布。

## 当前状态

最新真实模型结果见 [SD3_RESULTS.md](SD3_RESULTS.md)，早期软件验证留档见 [VALIDATION.md](VALIDATION.md)。SD3 Medium 授权已通过，完整模型已下载到
项目缓存，入口为项目根目录的 `models/sd3-medium`。大文件 SHA256 均核对成功。
1024×1024、28 步的真实 FP16/FP8 预检查，以及带 GPU 竞争检查的 20 条调试、50 条初评、
200×2 正式评估均已完成，队列于 2026-11-17 12:22:30 UTC 结束。
正式集两组各 1,200 条计时记录、400 对样本；完整性复核通过。
正式 FP8 Speedup 为 0.904774×，没有实现整体加速，峰值 allocated 显存约减少 10.29%。
早期共享 GPU 的原始结果另行保留，不与正式结果混合。详见 SD3_RESULTS.md。
不会自动改用其他预训练模型。`configs/sdxl.json` 是用户选择后才能执行的替代配置。
`configs/smoke_tiny_sd3.json` 只用于软件集成测试，不提供有意义的模型质量或加速结论。

## 环境

仓库克隆在 `/workspace/lab-cjh/users/wzk/quant-error-compensation/diffusers`，
独立环境在其上一级 `.venv`；原环境未改动。Python 3.11，PyTorch 2.9.1+cu126，
torchvision 0.24.1+cu126，TorchAO 0.15.0，当前仓库 editable 安装。
CUDA runtime 由 wheel 提供，不要求系统 nvcc。完整安装版本见 `environment.lock.txt`。
`setup.sh` 优先使用已有锁文件安装传递依赖，再单独 editable 安装当前仓库，不覆盖已有锁。
TorchAO 0.15.0 官方 wheel 对应 PyTorch 2.9.1；不能随意单独升级其中一个。

```bash
cd /workspace/lab-cjh/users/wzk/quant-error-compensation/diffusers/examples/research_projects/quant_error_compensation
# 当前环境已安装；在新机器重建时执行：
bash setup.sh
source env.sh
uv pip check
python -m pytest --confcutdir=. -q tests
```

`env.sh` 默认只暴露物理 GPU 5，UUID 为
`GPU-6b32b796-3c62-dd71-54e1-6c9241567535`。可通过下面方式改选**一张**卡：

```bash
export QEC_GPU_UUID=GPU-6b32b796-3c62-dd71-54e1-6c9241567535
source env.sh
```

脚本要求 CUDA 可见设备数恰好为 1，不使用多卡、CPU offload 或量化模拟。
共享环境中的原始运行标记 `shared_gpu: true`。开启竞争检查后，只有加载后和每次计时前后
均观察到唯一 compute process 的完整运行才标记 false；这不是调度器级独占预留。
其他进程由排队脚本等待，不由实验脚本停止。
推理峰值统计为当前进程的 allocated/reserved 显存，不把他人显存算成模型占用。
metadata 保留运行前后的 `nvidia-smi` 快照。

## 数据和模型准备

PartiPrompts 来自 `nateraw/parti-prompts`，保存数据 revision SHA。
按完整文本去重后，使用固定种子 20261116 洗牌；依次取校准 100、调试 20、初评 50、
正式 200 条，四个集合互不重叠。正式集每条种子为 42 和 2026，共 400 个配对样本。
调试及初评使用第一个种子。校准集当前不进行参数拟合，仅取第一条做 A/B 相同预热及 profiler。
后续任何补偿参数的拟合只能使用 calibration 集。

```bash
# SD3：需先取得模型页面访问权并在本机登录，Token 不写入配置或结果：
hf auth login
python prepare.py --config configs/sd3.json
```

即使模型权限检查失败，已完成的数据 manifest 仍会保留。
`prepare.py` 固定模型 revision，并生成 `data/sd3.resolved.json`；实验不能用浮动 main。
若已有本地完整 Diffusers 权重，将配置 `model_id` 改为本地目录，`model_revision` 写为权重
校验标识，直接传该配置运行。请保留本地权重清单及 SHA256，便于跨机器复现。

SD3 默认 1024×1024，28 步，guidance=7.0，FlowMatchEulerDiscreteScheduler，
max_sequence_length=256，batch=1。文本编码器（包括 T5）和 VAE 以 FP16 加载。
SDXL 备选默认 1024×1024，30 步，guidance=7.5，EulerDiscreteScheduler，batch=1。
VAE 仍遵循原 Pipeline 的 `force_upcast` 行为（如 SDXL 解码时升为 FP32），两组保持一致。
不同模型之间的结果不作加速比对比。

## 运行 A/B

```bash
# 一个 prompt 的端到端预检查；所有 output 目录必须是全新的：
bash benchmark.sh data/sd3.resolved.json debug outputs/sd3_precheck 1
# 20 prompts，1 seed，2 warmups，每个样本 3 次完整生成：
bash benchmark.sh data/sd3.resolved.json debug outputs/sd3_debug
# 50 prompts：
bash benchmark.sh data/sd3.resolved.json initial outputs/sd3_initial
# 200 prompts × 2 seeds，每组 1200 次计时生成：
bash benchmark.sh data/sd3.resolved.json formal outputs/sd3_formal
```

单独运行和重新计算指标：

```bash
python run.py --config data/sd3.resolved.json --split debug --group A --output outputs/check_A
python run.py --config data/sd3.resolved.json --split debug --group B --output outputs/check_B
python evaluate.py --fp16 outputs/check_A --fp8 outputs/check_B --output outputs/check_eval --device cuda
```

重复整个实验时使用新输出目录；每个样本每次生成均创建同种子的 CPU Generator。
结果保存像素 SHA256，报告同一组内重复生成是否逐像素一致。CUDA 运算不承诺跨软件版本
或跨 GPU 型号的逐位一致。配置、manifest、模型 revision、软件版本和 GPU UUID 都需一致。

B 组通过官方 `TorchAoConfig(Float8DynamicActivationFloat8WeightConfig(...))` 加载去噪网络：
SD3 为 Transformer，SDXL 为 UNet。采用 per-tensor E4M3 权重及动态 E4M3 激活，TorchAO v2。
只转换后端支持的层；卷积、归一化、attention、文本编码器、VAE 等不声称全部 FP8。
`linear_inventory.json` 逐层记录形状、权重类和实际 FP8 存储 dtype。
仅 `.to(float8)`、FP8 存储后解量化再做高精度 GEMM，都不能作为本项目 B 的计算证据。
两组均使用 `torch.no_grad()`；当前版本 TorchAO 的部分量化权重在 `inference_mode()`
下转置会出现 version_counter 错误，因此不使用该上下文，也不修改第三方库。

每次 B 运行在计时外执行 profiler，保存 `fp8_trace.json` 和 `fp8_evidence.json`：
从原生 trace 的 Input type 验证两个 `_scaled_mm` 操作数为 E4M3，并按 External id
直接关联对应 CUDA compute kernel。编译运行还要求所有这些 CPU 操作位于同线程的 compiled region 内。
cuBLAS 某些 kernel 名称为 `nvjet_*`，因此不会仅凭 kernel 名称判断精度。
无法建立证据时直接失败，不产生标记为已验证的 B 结果。
不使用自定义 TorchDispatchMode，也不把 Memset 或无关编译区域当作计算证据。

默认 A/B 均不编译，先验证可运行性；这可能让动态量化开销超过 FP8 GEMM 节省的时间。
如评估编译模式，请创建新配置，令 **A 和 B 同时** `compile: true`，再运行。
预热在计时前触发编译；profiler 和下载均排除。真实 SD3 的原生编译路径已验证，
但没有据共享 GPU 上的耗时声称正式加速。`configs/sd3_compile.json` 提供两组同时编译的配置。
编译前执行 `bash setup_toolchain.sh`，再 `source env.sh`；GCC/G++ 13.4 和缓存均位于项目根目录。
首次缺少编译器的失败，以及旧探针影响的编译预检查，都保留并标注，不算编译性能验收。

## 指标和计时定义

- CLIPScore：OpenAI CLIP ViT-L/14，`max(100 × cosine(image,text), 0)`，
  使用固定 revision 的 CLIPProcessor 原生图像预处理。文本最多 77 tokens，报告截断数量。
- LPIPS：AlexNet v0.1，原始分辨率 RGB 映射到 [-1,1]；B 与相同 prompt/seed 的 A 配对。
  质量指标取第 0 次重复的图片；所有重复图片仍保存，便于检查确定性。
- Latency：完整 pipeline 调用至 PIL 图像返回，包含 tokenize/text encoding、去噪和 VAE。
  不含下载、模型加载、PNG 写盘、质量评估及 profiler。每次计时前后 CUDA synchronize。
- 每组先用 calibration prompt 预热 2 次；每个样本重复 3 次。输出 mean/std/median/p95，
  另报告同一 prompt/seed 内的重复时间标准差均值。
- profiling 后、开始计时前执行 GC 和 CUDA 同步，记录排除的清理数量与耗时。旧原始运行的异常值保留，不自行剔除。
- Speedup：相同完整样本集合上 `mean_latency(A) / mean_latency(B)`；小于 1 表示变慢。
- Peak GPU Memory：每次推理前 reset_peak_memory_stats 后，记录当前进程 allocated/reserved 峰值。
  包含驻留模型和推理分配，不包含模型加载瞬间的峰值。报告各次记录及全组最大值。

评估拒绝不完整运行、配置不同、不同数据 manifest、缺失重复、缺失配对、不同 scheduler
或不同 GPU／软件环境／实验源码的组合。校验四集合大小及互斥、manifest SHA、每张图片的
尺寸与像素 SHA，并保留实验脚本快照。Scheduler 比较采样参数，不比较无语义的内部元数据顺序。
`--limit` 仅用于预检查，报告会标记 partial_split，不能充当完整正式集。
每组保存 metadata、manifest、JSONL、latency CSV、每次重复的 PNG 和层清单。
评估目录保存 quality.csv、summary.json、summary.csv 及带 A/B 标题的并排比较图。
不预设 FP8 一定快或一定显著掉画质；以真实模型实验为准。

## 无需 SD3 权重的软件验证

```bash
# 随机小型 SD3 Transformer，验证官方量化加载和真实 FP8 kernel：
python probe.py --output outputs/probe_new
# 公开 tiny 模型，测试整条工作流；不是 SD3 Medium 结果：
python prepare.py --config configs/smoke_tiny_sd3.json
bash benchmark.sh data/smoke_tiny_sd3.resolved.json debug outputs/tiny_smoke_new 2
```

如用户明确选择 SDXL 替代实验（无需 HF 登录），执行：

```bash
python prepare.py --config configs/sdxl.json
bash benchmark.sh data/sdxl.resolved.json debug outputs/sdxl_debug
```

SDXL 作为更轻量的备选，不包含 SD3 的 T5-XXL，但架构不同，结果不能推断 SD3。
SD3 权重就绪后应回到 SD3 独立运行 A/B。

## 空闲 GPU 队列

```bash
# 调试20条 → 初评50条 → 正式200条×2 seeds，使用全新的 tag：
bash run_suite.sh data/sd3_compile.resolved.json my_new_tag
# 单独要求等待空闲卡，并逐次检查是否出现其他 compute process：
QEC_REQUIRE_IDLE_GPU=1 bash benchmark.sh data/sd3_compile.resolved.json debug outputs/my_guarded_debug
```

运行期间观察到竞争时，保存失败记录并以退出码 75 结束；suite 使用新的 attempt 目录等待重试。
其他错误停止队列，不无限重试模型错误。状态文件为 `outputs/suite_<tag>.status`。
已完成的队列 tag 为 `guarded_compile_20261116`；项目根目录日志为 `sd3-suite-guarded.log`。
此前suite的后台评估任务已结束。重新执行请使用新 tag。队列不会占用第二张 GPU；
GPU 5 有其他任务时，只进行等待与查询。

## 小规模性能诊断（2026-11-18）

后续100条Prompt×3独立进程的稳定性复核已完成并审计，见 [稳定性结果](STABILITY_RESULTS.md)，每个进程各50组AB和BA随机配对，
不启用profiler。项目门槛为每轮完整生成平均耗时至少降低5%（Speedup ≥1.05263×），全部长尾保留。
用户随后指定使用GPU6：三轮在GPU6上从头运行，GPU5的结果保留作参考，不混入验收。
状态见 `outputs/stability_gpu6_20261118/status.txt`；复现时使用下列命令审计并生成报告。

```bash
source env.sh
QEC_GPU_UUID=GPU-a99f36c4-757c-90fc-2964-72493f2e0e42 bash stability.sh outputs/my_new_stability
python summarize_stability.py --input outputs/my_new_stability --report my_stability_report.md
```

两套模型同时驻留在一张H100以支持逐Prompt配对，显存统计不能与单模型峰值直接比较。
每个独立进程加载模型、预热、检查实际编译配置，输出原始计时、GPU遥测和源码快照。

三项诊断及 profiling 前后对照已完成，详见 [实测报告](PERFORMANCE_DIAGNOSIS.md)。
固定校准输入的 Batch 1/2/4 分别观察到 1.082×、1.076×、1.091× 端到端加速，每组每档计时3次。
该小样本不替换正式集的 0.905×。主要成本仍在 Transformer，历史十次长尾重放未复现，原因尚未确定；C/D 暂不开展。

在本研究目录使用已有环境运行，输出目录请使用新名称：

```bash
source env.sh
bash diagnose.sh outputs/my_new_diagnosis
python profile_control.py --group A --output outputs/my_new_diagnosis/profile_control/A
python profile_control.py --group B --output outputs/my_new_diagnosis/profile_control/B
python summarize_diagnosis.py --input outputs/my_new_diagnosis --report my_report.md
```

此前三项诊断只使用 GPU 5；保存组件 trace、批量/长尾 CSV、遥测和源码快照，无需重跑正式400样本。
三项性能诊断任务已结束；后续稳定性复核状态见本节开头。

## GPU6质量评估（100条Prompt）

[CLIPScore与LPIPS报告](QUALITY_RESULTS.md)：FP16/FP8 CLIPScore均值28.379728/27.590923，
配对LPIPS均值0.648657。使用与稳定性实验相同的100条formal Prompt、seed42；
补生成并保存200张原图，全部与稳定性第2、3轮hash一致，另保存100张并排图。
逐样本分数与汇总位于 `outputs/quality_gpu6_20261118/evaluation/`。
本次质量采集的附带Speedup为1.032362×，耗时降低3.13%，未达5%门槛，变化原因尚未定位；
此前三轮测速结果保留。本次未运行profiler，核心Pipeline/Scheduler未修改。

```bash
export QEC_GPU_UUID=GPU-a99f36c4-757c-90fc-2964-72493f2e0e42
source env.sh
python stability.py --round 3 --save-all-images --output outputs/my_quality_generation
python evaluate_quality.py --paired-run outputs/my_quality_generation --output outputs/my_quality_evaluation --device cuda
```

接口参考：[Diffusers TorchAO](https://huggingface.co/docs/diffusers/quantization/torchao)、
[TorchAO v0.15.0](https://github.com/pytorch/ao/tree/v0.15.0)、
[SD3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers)、
[PartiPrompts](https://huggingface.co/datasets/nateraw/parti-prompts)。
