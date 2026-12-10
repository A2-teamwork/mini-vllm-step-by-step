# 第四课 · 在独立环境里验证 Qwen3.6 单卡生成

本课在 103 的一张 H20 上验证 Qwen3.6-35B-A3B。已通过验收的代码版本为 `v0.1.0` 分支上的 `1141268`。首次搭建按以下顺序执行；复用已有环境时，从激活环境开始，启动推理前重新检查 GPU 占用。

## 1. 登录测试机，准备同一版本的代码

在本机终端用已有的 SSH 配置登录。将下列别名替换为自己的测试机别名。后续命令均在远端 Bash 中执行。

```bash
ssh YOUR_TEST_HOST
```

103 已有测试目录 `~/vllm-step-by-step-test`。在另一台机器搭建时，先把同一提交下的 `requirements.txt`、`mini_vllm/`、`experiments/` 和 `tests/unit/` 按原结构放入项目目录。如果使用 Git 检出，可以用 `git rev-parse --short HEAD` 核对提交。

```bash
cd ~/vllm-step-by-step-test
ls requirements.txt mini_vllm/engine.py experiments/compare_single.py tests/unit/test_generate.py
python3 --version
df -h . /tmp
```

实测使用 Linux x86_64 和 Python 3.10.12。检查四个文件均可读取。PyTorch 和 CUDA 依赖下载、解包都需要磁盘空间；本次在数据盘的项目目录存放虚拟环境和安装临时文件。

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

核对镜像地址和安装输出中的 `Looking in indexes`。预期 NumPy 2.2.6、PyTorch 2.9.1（构建号可带 CUDA 后缀）、Transformers 5.3.0、Accelerate 1.14.0。`pip check` 实测返回 `No broken requirements found.`。若安装时提示临时空间不足，检查 `df -h "$PWD/.pip-tmp"` 后用同一条带 `TMPDIR` 的安装命令重试。

## 4. 先跑 CPU 测试，再离线核对模型快照

```bash
python -B -m unittest discover -s tests/unit -v
```

103 实测收集 3 项，通过 3、失败 0、跳过 0。随后把 `MODEL_DIR` 替换为测试机上已下载的快照目录。下面的命令只读取配置、分片索引和文件大小，可以在等待空闲卡时执行。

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

对应快照应有 26 个分片，文件合计 71,903,776,776 字节。两项类名应为 `Qwen3_5MoeConfig` 和 `Qwen3_5MoeForConditionalGeneration`。若报无法识别 `qwen3_5_moe`，先回到第 2、3 步核实正在使用的解释器和 Transformers 版本。索引和 tokenizer 的 SHA-256 见[快照预检记录](03-qwen36-preflight.md)。

## 5. 复查单卡资源，启动对照

优先使用调度器分配的单卡。在宿主机直接运行时，先列出获准使用的 GPU，按 UUID 对照计算进程、利用率和可用显存。利用率是瞬时值，一张卡显示 0% 时仍可能有进程占用。此次成功运行前 CUDA 报告可用显存约 95 GiB，权重张量为 66.97 GiB；运行时还需要激活和临时缓冲空间。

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

进程内设备应显示 NVIDIA H20，索引为 `cuda:0`。对照脚本正常退出后，在日志中查找 `"limit": 1`、`"limit": 8` 两行，并按下表核对结果。若参考生成报 `use_model_defaults` 参数无效，核对第 1 步的代码版本。验收提交已移除该旧参数，显式设置单束贪心、关闭缓存，使用 temperature=1、top_p=1、top_k=0。

## 单卡验收实测结果

H20 上只加载一次 Qwen3_5MoeForConditionalGeneration，1026 个 BF16 参数张量和 3 个 FP32 buffer 均在 cuda:0。输入 `The first eight prime numbers are` 编码为 `[760,1118,7810,9944,4947,513]`。短 forward 的 logits 为 BF16，形状为 [1,6,248320]。生成配置使用 EOS 248044、248046 和 pad 248044。参考端试跑八步后，两组正式对照均因达到长度上限停止。

| 上限 | 两端实测新增 IDs | 两端 forward 的前缀与全 1 mask 长度 |
|---|---|---|
| 1 | [220] | 6 |
| 8 | [220,17,11,220,18,11,220,20] | 6、7、8、9、10、11、12、13 |

各阶段 CUDA 峰值单位为字节。

| 阶段 | allocated | reserved |
|---|---:|---:|
| 加载 | 70214746112 | 70269272064 |
| 短 forward | 70268791808 | 70286049280 |
| 候选输入试跑 | 70904138752 | 72752300032 |
| 1 步对照 | 70268795392 | 72752300032 |
| 8 步对照 | 70904138752 | 72752300032 |

复现时可逐行检查第八次调用：实际前缀应为六个输入 ID 加上前七个新增 ID，mask 应有十三个有效位。脚本同时断言两端每一步的完整前缀、mask 与最终新增 IDs。
