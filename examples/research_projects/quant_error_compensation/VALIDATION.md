# 早期软件验证留档（2026-11-16 UTC）

最新进展：SD3 授权和下载已完成，带竞争检查的真实模型 A/B 调试20、初评50、正式200×2
评估均已完成。2026-11-18 完整性复核和 28 项 CPU 测试通过；正式平均 Speedup 为 0.904774×。
**最新结果与当前状态以 [SD3_RESULTS.md](SD3_RESULTS.md) 为准。以下为初期排障和 tiny 验证的历史留档。**

**环境与软件流程可运行，SD3 Medium 预训练模型验收未完成。以下 tiny 数值只用于
检查软件输出，不能视为 SD3 Medium、SDXL 或正式测试集的实验结果。**

初期访问检查：用户已完成 HF 登录，`./hf auth whoami` 成功。
随后重新运行 `prepare.py --config configs/sd3.json`，模型仍返回 HTTP 403：
账号不在 authorized list，需要在 SD3 Medium 模型页面申请并取得访问权。
日志：[prepare-sd3-authenticated.log](../../../../prepare-sd3-authenticated.log)。
尚未下载 SD3 权重，也未开始该预训练模型的 A/B 实验。

## 环境及硬件

- 独立新目录：`/workspace/lab-cjh/users/wzk/quant-error-compensation/`。
- 仓库：hcx1999/diffusers，基准提交 `86ef420b17363c28e36ebad6b58555e9aa8feda2`，
  分支 `research/quant-error-compensation`；修改尚未提交或推送。
- Python 3.11.13，torch 2.9.1+cu126，torchvision 0.24.1+cu126，TorchAO 0.15.0，
  Diffusers 0.42.0.dev0（本地 editable），Transformers 5.4.0。
- 只使用物理 GPU 5：H100 80GB HBM3，SM90，UUID
  `6b32b796-3c62-dd71-54e1-6c9241567535`；驱动 550.127.08。
- 该卡有其他进程驻留，结果标记 shared_gpu。没有停止其他进程。
- `uv pip check`：94 个已安装包，依赖兼容。锁文件安装 dry-run：93 个非 editable 包，
  Would make no changes。未在另一台空机器验证重建。
- `python utils/check_ai.py` 及 `diffusers-cli skills list`：安装后执行成功。

## 模型与数据访问

官方 SD3 Medium 的固定 revision 为 `ea42f8cef0f178587cf766dc8129abd379c90671`。
下载 `model_index.json` 实际返回 HTTP 401 / GatedRepoError。环境未配置 HF Token，
用户说明没有 HF。**原因是权重访问权限，不是已证实的显存不足；未进行 SD3 完整模型加载。**
日志：[prepare-sd3.log](../../../../prepare-sd3.log)。

SDXL Base 的公开 model_index 请求返回 HTTP 200，是较轻量的备选，已提供配置。
用户尚未选择该替代方案，因此没有下载并运行 SDXL 预训练模型。

PartiPrompts 下载成功：1632 行，revision
`944b156abfdad7627c3221b5ec4f6a6fb060a197`。
固定随机划分后，calibration/debug/initial/formal 为 100/20/50/200 条，文本与 ID 全局唯一。
manifest 保存在 `data/parti_manifest.json`。正式配置每 prompt 有 2 个 seed，共 400 个样本；
这些正式预训练模型实验尚未执行。

## 实际 FP8 证据

`probe.py` 使用随机初始化的两层 SD3Transformer2DModel，通过本仓库官方
`from_pretrained(..., quantization_config=TorchAoConfig(...))` 重新加载。
权重和动态激活为 E4M3，剩余计算保持原精度，不是 fake quantization。
小型模型输出有限，输出 shape 为 `[2,16,16,16]`。
FP16 与 FP8 输出平均绝对差为 0.017652086913585663，**这不是图片质量指标**。

证据：[probe.json](outputs/synthetic_sd3_probe_verified/probe.json)、
[profiler trace](outputs/synthetic_sd3_probe_verified/fp8_trace.json)。
记录了真实 CUDA `_scaled_mm` 的 FP8 操作数与关联 GPU kernel。
某些 kernel 名称是 `nvjet_*`，因此判定不依赖名称含 fp8。

## 完整软件流程测试（tiny 测试夹具）

模型是公开随机测试模型 `hf-internal-testing/tiny-sd3-pipe`，revision
`309fbef85960712c84ff0793d3594951235fff9b`，**不是 SD3 Medium 的压缩版或替代验收**。
设置为 64×64、2 步、guidance=5、max_sequence_length=32，调试集前 2 条 prompt、seed=42。
每组 2 次预热、每个样本 3 次计时；每组共 6 次生成。

已实际执行：

```bash
source env.sh
python prepare.py --config configs/smoke_tiny_sd3.json
bash benchmark.sh data/smoke_tiny_sd3.resolved.json debug outputs/tiny_repro 2
```

| 测试夹具指标 | A：FP16 | B：FP8 |
|---|---:|---:|
| CLIPScore 均值 | 8.446193 | 8.400943 |
| LPIPS 对相同种子 A | 0（自比较） | 0.000133375 |
| Latency 均值 ± std（ms，n=6） | 35.444 ± 0.779 | 50.836 ± 2.503 |
| Latency p95（ms） | 36.466 | 54.560 |
| Speedup | 1.000× | 0.697232× |
| 峰值 allocated（MiB） | 40.907 | 51.879 |
| 峰值 reserved（MiB） | 60 | 64 |

该 tiny 工作负载下 FP8 更慢、推理峰值更高。不能据此预测大型预训练模型的表现。
随机测试模型的 CLIPScore/LPIPS 仅说明计算脚本跑通，不构成生成质量结论。

B 组实际有 17 个 FP8 Linear，profiler 记录 34 次 FP8 `_scaled_mm` 操作数及 5 类关联 kernel。
每组 6 张图片，共 12 张；并排图 2 张。两组内每个 prompt/seed 三次重复像素一致。
独立进程重复运行后，A/B 各 6 张图片与上次运行的像素哈希均相同。

产物：

- [summary.csv](outputs/tiny_repro/evaluation/summary.csv)、[summary.json](outputs/tiny_repro/evaluation/summary.json)
- [quality.csv](outputs/tiny_repro/evaluation/quality.csv)
- [并排图 1](outputs/tiny_repro/evaluation/comparisons/parti_0381_seed42.png)、[并排图 2](outputs/tiny_repro/evaluation/comparisons/parti_1346_seed42.png)
- [跨进程重复验证](outputs/tiny_repro/cross_process_reproducibility.json)
- [FP8 计算证据](outputs/tiny_repro/B/fp8_evidence.json)
- `outputs/tiny_repro/{A,B}/` 下的 metadata、源码快照、manifest、记录、latency.csv 和全部图片。

## 软件检查及修复

- `python -m pytest --confcutdir=. -q tests`：**17 passed**。
- `python -m ruff check .`：All checks passed。
- `python -m ruff format --check .`：10 files already formatted。
- `python -m compileall -q .`：执行成功。
- `bash -n setup.sh env.sh benchmark.sh`：执行成功。
- C 组实际 CLI 调用抛出 NotImplementedError，未创建结果目录；C/D 单元测试通过。

独立只读审查发现的三项重要缺口已修复，并有回归测试：
数据划分与 manifest 完整性、图片像素/尺寸/缺失校验、A/B 软件环境与实验源码指纹一致性。
首轮测试暴露并修复了以下兼容问题，失败日志与目录没有冒充成功结果：

1. 当前 Diffusers 要求 huggingface-hub>=1.32，与最初 Transformers 4.x 配置冲突；
   采用经依赖解析验证的 Transformers 5.4.0 + hub 1.33.0。
2. TorchAO 0.15 将随机 probe 的 128×128 per-tensor 权重误识别为 block scaling；
   probe 改为 256 hidden size，不修改第三方库，不据此声称所有小形状兼容。
3. tiny fixture 的位置编码限制为 96，最初 128×128 运行失败；测试配置明确改为 64×64。
4. `inference_mode()` 下 TorchAO 权重转置出现 version_counter 错误；A/B 均改为 no_grad，
   完整 CLI 从失败变为成功。
5. Scheduler 内部 `_use_default_values` 列表顺序随进程变化；比较实际采样参数，保留完整原始配置。

## 初期文件与当时剩余工作

仓库内只新增 `examples/research_projects/quant_error_compensation/`，没有更改核心文件：

- `backend.py`、`protocol.py`：官方量化加载、FP8 证据、协议与完整性校验。
- `prepare.py`、`run.py`、`evaluate.py`、`probe.py`：数据准备、推理、评估与硬件探针。
- `configs/{sd3,sdxl,smoke_tiny_sd3}.json`：正式首选、可选替代、软件测试配置。
- `setup.sh`、`env.sh`、`benchmark.sh`：独立环境、单 GPU 绑定、批处理入口。
- `requirements.txt`、`environment.lock.txt`：直接依赖与实际环境锁。
- `tests/test_{protocol,results,integrity,artifacts}.py`：17 项协议/产物回归检查。
- `.gitignore`、`PLAN.md`、`README.md`、`VALIDATION.md`：实验产物排除、计划和说明。

仓库之外的新工作目录包含 `.venv/`、下载缓存、运行日志和入口 README。

尚未完成：SD3 Medium FP16/FP8 成功生成、该预训练模型 20/50/200 prompts 的正式指标，
以及独占 GPU 上的稳定性能结论。需要可用的完整本地 SD3 权重，或明确选择公开 SDXL 替代。
编译路径尚未验证；C/D 方法未定义。没有填入任何未运行的正式实验数据。
