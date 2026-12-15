# 调用方等了多久，两个运行槽交付了多少 token？

[教程目录](../README.md) · v0.9.0 · 第 19 课　|　[源码：Metrics.report](../../../experiments/benchmark_service.py#L40) · [对应测试](../../../tests/unit/test_metrics.py#L7)

[计时点与公式](#在调用链上放置三个时间点) · [手算与实测](#先手算再看真机) · [运行命令](#复现与检查)

从[第 18 课](01-service.md#逐步回放)（提交 `8efc1c9`） 的 B、C、A 回放出发。B 的首个 ID 触发取消，C 的首个 ID 此时已提交，但仍在服务队列里。若用 GPU forward 结束时间作为两者首个 token 的时间，会漏掉 C 等待客户端再次拉取的时间。

## 在调用链上放置三个时间点

```mermaid
sequenceDiagram
    participant U as 回环 HTTP 客户端
    participant H as 服务处理器
    participant S as v0.8 调度器
    U->>H: 提交 B 的完整 JSON
    H->>H: received_ns，解析后、编码前
    H->>S: submit
    H-->>U: 回执携带 received_ns
    U->>H: 拉取下一个事件
    H->>S: step
    H-->>U: B 的 token 响应
    U->>U: 解码 JSON 后记 first_ns
    U->>H: 取消 A、B，继续拉取
    H-->>U: B 的 cancelled 事件
    U->>U: 记 finished_ns
```

同机服务与客户端使用同一单调时钟。接收时间取完整 JSON 解码后、模型分词前；首个与终止时间取客户端读完并解码相应 HTTP 响应后。TTFT 包含分词、排队、批次执行、拉取和响应开销。首次请求到达服务之前的传输不在这个窗口内。基准由一个进程内的两个线程走真实回环 HTTP，模型只加载一次。

`Metrics.receive` 按请求 ID 保存回执里的纳秒数，`deliver` 在每次读到事件时计数。终止事件只记录时间。序号为 1 的普通 token 和 EOS 均计入分子，运行中取消保留已交付的前缀。等待中取消的 A 计 0 个 token，TTFT 为 null；A 的终止时间仍参与整轮窗口。[指标实现](../../../experiments/benchmark_service.py) · [服务回执与事件读取](../../../experiments/replay_service.py)

```python
ttft_ms = (first_ns - received_ns) / 1e6  # 只对有 token 的请求求值
window_ns = max(finished_times) - min(received_times)
tokens_per_second = sum(delivered_counts) * 1e9 / window_ns
```

一次输出的单位是一个已交付 ID。上游 `13148496` 在 `vllm/benchmarks/serve.py` 用各输出长度之和除以总耗时。本版沿用同一量纲，直接统计原始事件，可避免从展示文本重新分词造成的差异。整个窗口包含主动取消和缓冲交付所耗时间。因而复测时拉取方式和请求集都要固定。

## 先手算，再看真机

CPU 必验的 `test_ttft_and_tokens_per_second` 注入可控时钟，10.000 秒接收，10.125 秒首次可读，12.000 秒终止。断言 TTFT 为 125 ms，8 个 ID / 2 秒为 4 token/s。另一个 UT 将同窗内的 B 改为只交付 1 个 token，A 在队列中取消；断言吞吐为 0.5 token/s、B 为 125 ms、A 无样本。两个 UT 均通过，Windows / Python 3.12.10 与 Linux / Python 3.10.12 最终各通过全部 56 项。[指标 UT](../../../tests/unit/test_metrics.py)

GPU 必验固定贪心、服务窗口 14、同时接纳 2 个请求、5 个块、块长 2。每轮按 B、C、A 顺序立即入队，生成额度均为 3。B、C、A 的输入 ID 分别是 `[760,1118,7810]`、`[760,1118]`、`[760]`。读到 B(1) 后取消 A、B。一次加载后先完成单请求 1/8 步对照，再做 1 轮相同负载预热和 3 轮正式测量；轮间等待结束并使用新 ID。每轮开始前同步 GPU 并重置 PyTorch 显存峰值，结束后再同步读取。三轮观察到同一事件顺序。

| 拉取次序 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| 可见事件 | B(1)=3665 | C(1)=3065 | A cancelled | B cancelled | C(2)=567 | C(3)=1144 | C length |

| 正式轮 | B TTFT（ms） | C TTFT（ms） | A TTFT | 窗口（s） | 输出数 | token/s |
|---|---:|---:|---|---:|---:|---:|
| 1 | 436.082 | 436.779 | 无样本 | 0.579827 | 4 | 6.899 |
| 2 | 431.741 | 432.524 | 无样本 | 0.584927 | 4 | 6.838 |
| 3 | 426.457 | 425.407 | 无样本 | 0.569231 | 4 | 7.027 |

三轮 9 个请求中有 6 个首 token 样本，平均 TTFT 为 **431.498 ms**。12 个输出 ID 除以三个窗口之和 1.733984773 秒，得到 **6.920 token/s**。NVIDIA H20 单卡，总显存 102,363,824,128 字节，启动前空闲 102,023,102,464 字节，驱动 580.159.03。每轮峰值 allocated 为 70,541,785,088 字节，reserved 为 72,754,397,184 字节；后者包含同一进程前序阶段留在 CUDA 分配器中的预留。逐轮原始行保留了硬件 UUID、纳秒时间戳、事件和计数，可独立复算。[真机原始数据](../../acceptance/v0.9.0-h20.jsonl)

## 复现与检查

从仓库根目录在[项目虚拟环境](../v0.1.0/02-test-environment.md)执行。GPU 选择已分配且启动前空闲的单 H20，模型使用离线 Qwen3.6-35B-A3B 快照。第一条是 CPU 指标 UT，第二条是本版真机必验，两者均已实测通过。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_metrics.py -v
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" python -B -m experiments.compare_single \
  --model-dir "$MODEL_DIR" --max-model-len 14 --compare-service
```

可把 CPU 用例的第一帧推迟到 10.250 秒，同时保持终止时刻为 12 秒，重新推导 TTFT 和吞吐各会怎样变化。正式复验使用冻结的原始口径和请求集。[终版验收清单](../../acceptance/v1.0.0.md)

---

[上一课：18 HTTP 协议与回放](01-service.md) · [教程目录](../README.md) · [下一课：20 独立复现与验收](../v1.0.0/01-independent-reproduction.md)
