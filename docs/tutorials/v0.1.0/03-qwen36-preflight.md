# 第三课 · 在 103 上复核 Qwen3.6 的单卡运行条件

本轮沿用第二课的对照入口（实现 commit `d2cd3cf`，工作树基线 `285acb7`）。2026-12-10 验收对象已切换为 Qwen3.6-35B-A3B。复测从读权重索引、编码同一个短输入开始，再检查模型类和单卡余量。

| 103 上的观测 | 实测值 |
|---|---|
| 权重 | 索引引用的 26 个分片均存在，文件合计 71,903,776,776 字节，张量数据 71,903,645,408 字节（66.97 GiB） |
| 快照 SHA-256 | 权重索引 `41b9356101ebf8e7519e150dc811f80c4226e727301fbb032b890f006ed0be83`，tokenizer.json `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| 配置 | `qwen3_5_moe`，目标类 `Qwen3_5MoeForConditionalGeneration`，文本 BF16，40 层，宽度 2048，16 个注意力头、2 个 KV 头，上下文 262144，RoPE theta 10000000 |
| 离线环境 | Python 3.10.12，PyTorch 2.9.1，Transformers 4.57.6，tokenizers 0.22.1，accelerate 1.14.0 |
| 设备 | 8 张 H20，每张总显存 97871 MiB。两次查询均显示每张卡有计算进程，包含瞬时利用率为 0% 的卡 |

普通文本 `The first eight prime numbers are` 经过快照的 Qwen2TokenizerFast 得到 `[760,1118,7810,9944,4947,513]`，mask 为六个 1。tokenizer 的 EOS 为 248046，文本配置 EOS 为 248044，生成配置包含这两个 EOS，pad 为 248044。离线 AutoConfig 在识别 `qwen3_5_moe` 时抛出 ValueError。此次在模型加载前结束。设备放置、峰值显存、生成 IDs、逐步 mask 及候选输入能否生成满八步均待测。

## 从仓库根目录重试

在支持上述架构的环境先确认离线配置能够解析，再复查获准使用的 GPU。以下前两项为本次已执行的预检的复现命令，最后一步为待测的 GPU 必验项。

```bash
export HF_HUB_OFFLINE=1
export MODEL_DIR=/path/to/local/Qwen3.6-35B-A3B
python -c 'import os; from transformers import AutoConfig; print(AutoConfig.from_pretrained(os.environ["MODEL_DIR"], local_files_only=True).architectures)'
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" python -m experiments.compare_single --model-dir "$MODEL_DIR"
```

预期两端在同一模型实例上分别生成 1 和 8 个新增 ID，每个 ID 精确相等。对这个输入，第八次 forward 的 IDs 和 mask 应均为 `[1,13]`。练习时可改动 prompt，检查第八次长度是否随初始长度 L 变为 L+7。完整 CPU 回归命令为 `python -B -m unittest discover -s tests/unit -v`，本次实测收集 3，通过 3，失败 0，跳过 0。
