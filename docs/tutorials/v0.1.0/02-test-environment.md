# 运行附录 · 在独立环境中运行单卡示例

[教程目录](../README.md) · v0.1.0 · 运行附录　|　[源码：run](../../../experiments/compare_single.py#L217) · [首次 CPU 测试](../../../tests/unit/test_generate.py#L33)

[检出代码](#1-登录测试机准备同一版本的代码) · [虚拟环境](#2-创建并激活独立的-python-环境) · [安装依赖](#3-配置国内镜像安装并核对依赖) · [快照校验](#4-先跑-cpu-测试再离线核对模型快照) · [单卡对照](#5-复查单卡资源启动对照)

以下命令使用 Linux、Python 3.10 和本地 Qwen3.6-35B-A3B 快照。首次搭建从项目目录开始；已有虚拟环境时可直接激活。

## 新增代码模块 · 环境准备后运行哪些检查

v0.1.0 的单卡入口是 `experiments/compare_single.py`。下表按执行顺序说明后面的命令会走到哪段代码，以及每段检查的成本。[单卡对照源码](../../../experiments/compare_single.py)

| 位置 | 功能与收益 | 代价 |
|---|---|---|
| `requirements.txt` | 固定四项直接依赖的版本，便于在独立环境中复用同一组模型和张量接口 | 首次安装需要下载依赖并占用磁盘空间 |
| `run(args)` | 加载前读取分片索引，比较权重字节数与单卡空闲显存。权重本身就放不下时可提前报错 | 需要读取索引和分片文件大小，这个估算只覆盖权重 |
| `compare` → `observe`、`check_rows` | 让同一模型分别走手写循环与参考端。用 forward 前置钩子记录实际 IDs 和 mask，逐步检查两端是否都收到了预期的完整前缀 | 两端各运行一遍生成，钩子还需将设备上的输入复制到主机以供核对 |

**加载前检查写在哪里？** 提交 `626fc67` 的 `experiments/compare_single.py::run` 在读取快照索引后、进入加载阶段前检查可用显存。下列伪代码省略日志、单卡数量和配置检查，仅保留显存判断的位置。

```python
tensor_bytes = int(index["metadata"]["total_size"])
free, _ = torch.cuda.mem_get_info()
if free <= tensor_bytes:
    errors.append("可用显存不足以容纳原精度权重")
if errors:
    raise RuntimeError("\n".join(errors))
engine = load_model(path, device="cuda:0", trust_local_tokenizer=args.trust_local_tokenizer)
```

例如空闲 60 GiB、索引记录权重 67 GiB，脚本会在分配模型前报错。通过这一步只说明权重字节数小于当前空闲显存，后续 forward 还需要临时张量。

## 1. 登录测试机，准备同一版本的代码

在本机终端用已有的 SSH 配置登录。将下列别名替换为自己的测试机别名。后续命令均在远端 Bash 中执行。

```bash
ssh YOUR_TEST_HOST
```

进入包含源码的项目根目录。示例路径可替换成自己的检出位置。

```bash
cd /path/to/vllm-step-by-step
ls requirements.txt mini_vllm/engine.py experiments/compare_single.py tests/unit/test_generate.py
python3 --version
df -h . /tmp
```

检查四个文件均可读取。PyTorch 和 CUDA 依赖下载、解包都需要磁盘空间；可在数据盘的项目目录存放虚拟环境和安装临时文件。

## 2. 创建并激活独立的 Python 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)'
```

解释器路径应以当前项目的 `.venv/bin/python` 结尾，第二行应为 `True`。重新登录时进入同一目录，再执行 `source .venv/bin/activate` 即可使用已安装的包。

## 3. 配置国内镜像，安装并核对依赖

清华 PyPI 镜像用于安装 Python 包。这里的 `--site` 将设置写入当前虚拟环境的 `pip.conf`。四项直接依赖的版本由仓库固定。[requirements.txt](../../../requirements.txt)

```bash
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip config --site get global.index-url
mkdir -p .pip-tmp
TMPDIR="$PWD/.pip-tmp" python -m pip install -r requirements.txt
python -m pip check
python -c 'from importlib.metadata import version; print({p: version(p) for p in ("numpy", "torch", "transformers", "accelerate")})'
```

核对镜像地址和安装输出中的 `Looking in indexes`。预期 NumPy 2.2.6、PyTorch 2.9.1（构建号可带 CUDA 后缀）、Transformers 5.3.0、Accelerate 1.14.0。`pip check` 应返回 `No broken requirements found.`。若安装时提示临时空间不足，检查 `df -h "$PWD/.pip-tmp"` 后用同一条带 `TMPDIR` 的安装命令重试。

## 4. 先跑 CPU 测试，再离线核对模型快照

```bash
python -B -m unittest discover -s tests/unit -v
```

把 `MODEL_DIR` 替换为测试机上已下载的快照目录。下面的命令只读取配置、分片索引和文件大小，可以在等待空闲卡时执行。

```bash
export MODEL_DIR=/path/to/local/Qwen3.6-35B-A3B
export HF_HUB_OFFLINE=1
python - <<'PY'
import json
import os
from pathlib import Path
import transformers

root = Path(os.environ["MODEL_DIR"])
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
print("分片数和文件总字节数", len(shards), sum((root / s).stat().st_size for s in shards))
config = transformers.AutoConfig.from_pretrained(root, local_files_only=True)
print("配置类和模型类", type(config).__name__, getattr(transformers, config.architectures[0]).__name__)
PY
```

对应快照应有 26 个分片，文件合计 71,903,776,776 字节。两项类名应为 `Qwen3_5MoeConfig` 和 `Qwen3_5MoeForConditionalGeneration`。若报无法识别 `qwen3_5_moe`，先回到第 2、3 步核实正在使用的解释器和 Transformers 版本。配置与加载过程见[从模型快照构造后端](01-single-request.md#从快照构造真实后端)。

## 5. 复查单卡资源，启动对照

**为什么预检要读分片索引里的字节数？** 一个含 N 个元素、每元素占 b 字节的张量，需要 N × b 字节存储。全模型的权重占用可以按张量逐项相加。以本例索引中的 71,903,645,408 个张量字节计算，除以 2³⁰ 约为 66.97 GiB。MoE 每个 token 只路由到部分专家，而本例的加载器会把所有专家权重都放到同一设备上，所以估算常驻权重时要计入全部专家。

第一次 forward 还会产生中间激活、输出 logits 和算子临时缓冲。由此可知，权重本身就超过空闲显存时，加载前便可以拒绝运行；权重装得下时，还要通过下面的单卡对照测量实际峰值。[加载与 forward 分阶段测量](../../../experiments/compare_single.py)

优先使用调度器分配的单卡。在宿主机直接运行时，先列出获准使用的 GPU，按 UUID 对照计算进程、利用率和可用显存。利用率是瞬时值，一张卡显示 0% 时仍可能有进程占用。这个快照的张量约为 66.97 GiB，还需为激活值和临时缓冲预留显存。

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

将下面的示例 UUID 换成选中的真实值。启动前再次确认该卡无计算进程、利用率为 0% 且显存足够。在调度器作业中沿用分配的单卡可见性，直接执行 Python 检查和对照命令。

```bash
export ALLOCATED_GPU_UUID='GPU-替换为获准使用的空闲卡UUID'
nvidia-smi -i "$ALLOCATED_GPU_UUID" --query-compute-apps=pid,used_memory --format=csv
nvidia-smi -i "$ALLOCATED_GPU_UUID" --query-gpu=memory.free,utilization.gpu --format=csv
export CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID"
python -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))'
set -o pipefail
python -B -m experiments.compare_single --model-dir "$MODEL_DIR" 2>&1 | tee q36-run.log
```

脚本将绑定的卡作为 cuda:0 使用。在日志中查看 side、step、ids 和 mask_shape，可以沿每一步对应到引擎与后端之间的 forward 调用。模块关系和字段含义见[架构教程](01-single-request.md)。

---

[回到正文：01 单请求贪心生成](01-single-request.md) · [教程目录](../README.md) · [继续学习：02 请求预算与停止条件](../v0.2.0/01-request-budget.md)
