# 第二课 · 用同一份权重核对两个生成循环

起点是[第一课](01-single-request.md)完成后的 `8fa03a1`，本课实现为 `d2cd3cf`。第一课用脚本选好了每一步的最高分。这一课要问：把分数表换成真实 forward，从相同的六个输入 ID 开始，两端能否独立选出相同的第一个词，并连续一致八步？

## 先算单卡需要装下什么

2026-12-10 离线读取 Qwen4-35B-A3B 的权重索引和全部 33 个 safetensors 分片头。文件共 113,646,722,552 字节，张量数据共 113,646,523,896 字节，即 **105.84 GiB**。其中有 56,823,261,808 个 BF16 元素和 35 个 int64 元素。按模型名中的 35B 估算会低估这个快照的实际体积。

预检时 H20 总容量 97,871 MiB，启动前可用 97,622 MiB（95.33 GiB），利用率 0%，无计算进程。复查后按 UUID 绑定单卡，进入 CUDA 进程后可用 102,023,102,464 字节。仅按原精度放置完整张量已经超过单卡容量，推理还需要临时张量。加载、短 forward、1 步和 8 步均未启动，因此参数和 buffer 的实际设备分布、logits dtype、各阶段 allocated/reserved 峰值均待测。

| 核对项 | 本轮读到的值 |
|---|---|
| 模型类型、目标类 | `qwen4_moe`、`Qwen4MoeForConditionalGeneration`，顶层无 auto_map 或量化配置 |
| 文本配置 | BF16，40 层，宽度 2048，16 个注意力头，2 个 KV 头，最长 1,048,576；RoPE theta 为 10,000,000，partial rotary factor 为 0.25 |
| EOS 和 pad | 文本配置 EOS 248044；原生 tokenizer EOS 248046、pad 248044；生成配置 EOS 集合为 248046 和 248044，pad 为 248044 |
| 快照指纹（SHA-256） | 权重索引 `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`；原生词表 `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` |
| 实测环境 | Linux 5.15、Python 3.10.12、PyTorch 2.9.1、Transformers 4.57.6、tokenizers 0.22.1、accelerate 1.14.0 |

另一个独立阻塞出现在离线 `AutoConfig.from_pretrained`：当前 Transformers 对 `qwen4_moe` 抛出 ValueError，且未导出配置指定的模型类。快照声明的 Transformers 版本为 `5.26.0.dev0`。实际加载仍需要验证能识别该架构的环境。

## 从六个输入 ID 到两条轨迹

原生 tokenizer 来自快照内的 `tokenization_qwen4.py` 和 `encoding_qwen4.py`。离线编码普通字符串 `The first eight prime numbers are` 实测得到 `[760,1118,7810,9944,4947,513]` 和六个 1。它是候选输入；目标模型是否会在前八步触发 EOS 仍待参考端确认。

1. [后端](../../../mini_vllm/transformers_backend.py)从配置取得模型类，通过 `device_map={"": "cuda:0"}`、原生 dtype 和 eval 模式加载一次。[对照入口](../../../experiments/compare_single.py)逐项记录参数及 buffer 的设备和 dtype，随后做一次短 forward，读取 logits 的形状与精度。
2. 两端在推理模式下共用模型实例。手写端复制初始 IDs 和 mask；参考端从同样的值创建独立张量。参考端先试跑八步确认长度与 EOS。正式两组使用贪心、单束、关闭 cache，显式对齐 EOS 和 pad。重新构造 GenerationConfig，关闭模型默认生成参数的合并，保留中性的重复惩罚和长度约束。
3. `observe` 把只读 pre-hook 挂在同一模型的 forward 边界，每条轨迹记录实际 IDs 和 mask。第 1 步预期输入形状为 `[1,6]`，第 2 步为 `[1,7]`，第 8 步为 `[1,13]`。`check_rows` 逐步核对前缀内容和每个有效位。隐式 mask 需要另外取得等价证据才能通过这项核验。
4. 参考输出切去前六个 ID，然后逐项比较新增 IDs，容差为零。上限 1 和 8 都必须恰好生成足额 token。有分歧时日志给出首个分歧步、共同前缀、输入长度、两侧选词及停止原因。目标模型本轮没有产生新增 IDs。

本地只读 vLLM commit `13148496dec601c2ccecb732ce9cc3c073c3e440` 的 `vllm/v1/worker/gpu/model_runner.py` 在模型初始化路径中调用 `model_loader.load_model(...)`，将返回实例保存为 `self.model`。本课的 TransformersBackend 同样持有一个模型实例，两条调用路径只切换生成逻辑，这样权重加载与单步采样可分别定位。

## 复现与重试

CPU 必验已实测。在仓库根目录、Windows 11、Python 3.12.10 环境，依赖可通过 `python -m pip install numpy==2.5.4` 安装。

```powershell
python -B -m unittest discover -s tests/unit -v
```

预期及实测均为收集 3、通过 3、失败 0、跳过 0。[用例](../../../tests/unit/test_generate.py)分别核对末位置与新增文本、首步 EOS、连续八次完整前缀。另以 CPU 上随机初始化的单层 GPT-2 检查了 hook 和参考调用路径；输入 `[1,2]` 时两侧 1 步均为 `[8]`，8 步均为 `[8,8,8,5,5,5,5,5]`，实际 mask 长度均为 2 至 9。

GPU 必验命令在 103 实际执行到预检，退出码为 1。重试需要可离线加载目标架构的环境，以及足以容纳 105.84 GiB 原精度张量和运行时开销的单卡。使用调度器已分配的卡，或在获准的宿主机卡上复查计算进程、利用率和空闲显存后按 UUID 绑定。从仓库根目录运行：

```bash
export MODEL_DIR=/path/to/local/Qwen4-35B-A3B
export CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID"
export HF_HUB_OFFLINE=1
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.total,memory.free,utilization.gpu --format=csv
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,used_memory --format=csv
python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --trust-local-tokenizer
```

练习：在预检通过的环境更换 `--prompt`，先核对打印的初始长度 L，再对照两端第八行是否都含 L+7 个有效位。下一轮须在目标快照上补齐设备和精度、显存峰值、两组新增 IDs、逐步 mask 与停止状态，才能判定 v0.1.0 可发布。
