# v0.9.0 · HTTP 服务与指标：客户端怎样拿到 token，怎样计算等待时间？

[教程目录](../README.md) · [上一版：流式输出与取消](../v0.8.0/01-token-stream-and-cancel.md) · [服务源码](../../../mini_vllm/service.py) · [迭代记录](../../../CHANGELOG.md)

v0.8.0 的调用方式是 Python 直接调用 `scheduler.stream()`。v0.9.0 在外面加了一层本机 HTTP：客户端用 JSON 提交请求、拉取事件、取消请求。模型和调度器没有换一套，HTTP 服务只是把已有的 `submit`、`cancel` 和 `Step.events` 暴露出来。

本课只用一条回放主线：先提交 B、C、A；B 的第一个 token 到达客户端后，取消 A 和 B；C 继续生成到 `length`。先看事件怎样跨过 HTTP，再看同一批事件怎样计算 TTFT 和输出吞吐。

1. [HTTP 服务到底包住了什么？](#问题一http-服务到底包住了什么)
2. [客户端怎样一步步拿到事件？](#问题二客户端怎样一步步拿到事件)
3. [取消和资源释放发生在哪一层？](#问题三取消和资源释放发生在哪一层)
4. [TTFT 和 token/s 从哪些时间点计算？](#问题四ttft-和-tokens-从哪些时间点计算)
5. [为什么取消请求没有 TTFT？](#问题五为什么取消请求没有-ttft)
6. [怎样验证服务回放和指标？](#问题六怎样验证服务回放和指标)

## 问题一：HTTP 服务到底包住了什么？

先把进程里的对象画出来。HTTP 服务没有为每个请求新建一个 Engine；启动服务时只加载一次模型，创建一个 Scheduler，然后所有 HTTP 请求都通过这个 Scheduler。

```text
客户端
  │ HTTP JSON
  ▼
Handler
  │ submit / cancel
  ▼
Scheduler
  │ step() → Step.events
  ├── 运行槽和等待队列
  ├── KV 块池
  └── 模型 backend
```

[`Service`](../../../mini_vllm/service.py#L13) 是 `HTTPServer` 的子类，持有一个 `scheduler` 和一个 `pending` 事件队列。它只提供三个 POST 路径：

| 路径 | 客户端发送 | 服务端做什么 | 返回 |
|---|---|---|---|
| `/requests` | `request_id`、`prompt`、`max_new_tokens` | 调用 `scheduler.submit` | `request_id` 和 `received_ns` |
| `/cancel` | `request_id` | 调用 `scheduler.cancel` | `accepted: true/false` |
| `/events/next` | `{}` | 先取缓存事件，缓存空时才调用 `scheduler.step()` | 一个 token、一个终止事件或 `null` |

例如提交 B：

```json
POST /requests
{"request_id":"B","prompt":"The first eight","max_new_tokens":3}
```

成功响应不是 token，而是：

```json
{"request_id":"B","received_ns":10000000000}
```

`received_ns` 是服务端解析完整 JSON 后用同机 `monotonic_ns()` 记录的接收时刻，后面的指标会用它作为 TTFT 起点。

非法预算、非法 JSON 或重复 ID 返回 400。一次非法提交不会把服务弄坏；修正参数后可以继续提交同一个此前未成功入队的 ID。[服务测试](../../../tests/unit/test_service.py#L61)

## 问题二：客户端怎样一步步拿到事件？

### 第一次拉取才驱动模型

`/events/next` 不是“从一个已经后台生成的队列取数据”。服务端只有在 `pending` 为空时才调用一次 `scheduler.step()`：

```python
if not self.pending:
    self.pending.extend(self.scheduler.step().events)
return asdict(self.pending.popleft()) if self.pending else None
```

假设第 1 步同时执行 B 和 C，产生三个事件中的前两个：

```text
Step.events = [B token, C token]
```

客户端连续两次拉取时：

```text
第 1 次 /events/next → B(1)
第 2 次 /events/next → C(1)
```

第二次并没有再次调用模型，因为 C(1) 还在 `pending` 中。只有第三次拉取、并且 `pending` 已空，才可能启动下一次 `scheduler.step()`。

因此，HTTP 端点一次只返回一个事件，但模型每一步仍可能为多个请求产生一组事件。一个慢客户端会让 `pending` 清空得更慢，也会推迟后续 step 和所有请求的交付。本版是单消费者、同步、回环 HTTP，不是后台异步推送服务。

### 一条完整事件时间线

B、C、A 按这个顺序提交，两个运行槽，额度均为 3：

```text
提交阶段：B 入队，C 入队，A 入队

拉取 1：B(1)=3
         客户端此时发送 cancel(A)、cancel(B)

拉取 2：C(1)=2
         A cancelled
         B cancelled

拉取 3：C(2)=3
拉取 4：C(3)=3
拉取 5：C finished(length)
拉取 6：null
```

为什么拉取 2 还能看到 C(1)？因为 B、C 在第 1 个调度步中一起执行，`Step.events` 已经包含 B(1) 和 C(1)。客户端只是在读同一个已提交事件列表。取消 A、B 不会撤回 C 已提交的事件。

为什么 A 没有 token？A 在 waiting 队列中，取消先登记，下一次提交时直接生成 `FinishedEvent("A", "cancelled")`，没有执行模型。

为什么 B 保留一个 token？B 的第一个 token 已在客户端拉取前提交，取消只能阻止后续 token。B 的 `new_ids` 保留 `[3]`，然后生成 `FinishedEvent("B", "cancelled")`。

## 问题三：取消和资源释放发生在哪一层？

HTTP 只负责转发取消意图。真正的终结仍发生在调度器提交阶段。

```text
POST /cancel(B)
      │
      ▼
Scheduler.cancel(B)
      │ 只登记 _cancelled
      ▼
下一次 scheduler.step()
      │
      ▼
_commit()
  ├── B.status = finished
  ├── B.stop_reason = cancelled
  ├── B.cache = None
  ├── PagedKV.release(B)
  ├── 运行槽变成 None
  └── 产生 FinishedEvent(B, cancelled)
```

服务端收到 `/cancel` 后只返回：

```json
{"accepted":true}
```

`accepted=true` 只表示这次取消意图第一次登记成功，不表示终止事件已经返回。客户端还必须继续拉取事件，直到看到：

```json
{"request_id":"B","reason":"cancelled"}
```

重复取消、未知 ID 或已经自然完成的请求返回 `accepted=false`。已交付的 token 不会被 HTTP 层撤回；KV 块和运行槽也不会在 `cancel()` 这一行立即给 C，必须等提交阶段完成，再等下一次成员选择。

同一回放的状态变化可以写成：

| 时刻 | B | A | C | 物理资源 |
|---|---|---|---|---|
| 第 1 步提交后 | 已交付 1 token，运行中 | waiting | 已交付 1 token，运行中 | B/C 占槽和块 |
| cancel(A)、cancel(B) 后 | 取消意图已登记 | 取消意图已登记 | 继续运行 | 资源尚未释放 |
| 第 2 步提交后 | cancelled，保留 1 token | cancelled，0 token | 继续运行 | B 的槽和块释放 |
| 后续 step | 不再执行 | 不再执行 | 继续生成 | C 独占可用资源 |

## 问题四：TTFT 和 token/s 从哪些时间点计算？

服务端和客户端在同一台机器上使用同一单调时钟，但两个指标的时间点不同。

```text
服务端收到并解析 /requests JSON
        │ received_ns：TTFT 起点
        ▼
分词、排队、模型执行、事件等待、HTTP 往返
        │
客户端读完并解析第一个 token 响应
        └──── first_ns：TTFT 终点

客户端读完终止事件
        └──── finished_ns：请求终点
```

### TTFT

对至少交付过一个 token 的请求：

```python
ttft_ms = (first_ns - received_ns) / 1e6
```

它包含：

- 服务端编码提示词的时间
- 在等待队列中的时间
- 等待运行槽的时间
- prefill/decode 的模型执行时间
- 客户端拉取事件和 HTTP 响应时间

它不包含客户端发出 HTTP 请求之前已经消耗的时间，因为起点是服务端收到完整 JSON 之后。

### 输出吞吐

`Metrics` 只统计已经交付的原始 token ID，不重新对展示文本分词。设所有请求的最早接收时间为 `start`，最晚终止事件被客户端读完的时间为 `end`：

```python
window_ns = max(finished_ns) - min(received_ns)
tokens_per_second = delivered_token_count * 1e9 / window_ns
```

取消的请求保留已经交付的前缀，所以 B 交付过 1 个 token，就计数 1。等待中取消的 A 没有 token，计数 0。终止事件本身不计入 token 数。

## 问题五：为什么取消请求没有 TTFT？

TTFT 衡量“从收到请求到交付第一个 token”。如果请求在 waiting 队列中被取消，从未执行模型，也没有 `first_ns`：

```text
A：received_ns = 10.010 s
   first_ns    = None
   finished_ns = 11.000 s
   tokens      = 0
   TTFT        = None
```

A 仍然有 `finished_ns`，因此它会影响整轮观测的结束时间；但它没有首 token，所以不进入 TTFT 样本。

B 如果交付一个 token 后取消：

```text
B：received_ns = 10.000 s
   first_ns    = 10.125 s
   finished_ns = 11.000 s
   tokens      = 1
   TTFT        = 125 ms
```

这两个概念不要混为一谈：

- TTFT 是每个有首 token 请求的首 token 延迟。
- `tokens_per_second` 是整组请求从最早收到到最晚结束的窗口吞吐。
- cancelled 是终止原因，不会自动把此前交付的 token 删除。

CPU 指标测试把时钟固定为 10.000 秒收到请求、10.125 秒读到首 token、12.000 秒读到终态。因此 8 个 token / 2 秒 = 4 token/s，TTFT = 125 ms。[指标测试](../../../tests/unit/test_metrics.py#L7)

## 问题六：怎样验证服务回放和指标？

### 先验证 HTTP 回放

从仓库根目录，在[项目环境](../v0.1.0/02-test-environment.md)中安装锁定依赖：

```bash
python -m pip install -r requirements.txt
```

运行服务测试：

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_service.py -v
```

`test_cli_replay_matches_direct_commits` 做两次运行：

1. 在进程内直接使用 Scheduler 生成一份预期事件。
2. 启动独立 `mini_vllm.service` 进程，再用 HTTP 客户端回放同样的提交、拉取和取消。

最后逐项比较两个事件列表，包括 request ID、token ID、每请求序号、终止原因和跨请求顺序。服务进程和直接调用必须得到相同结果。

手工运行：

```bash
python -B -m mini_vllm.service --model-dir "$MODEL_DIR" --device cuda:0 --port 8000
python -B -m experiments.replay_service --port 8000
```

### 再验证指标公式

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_metrics.py -v
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

指标测试覆盖两种情况：

- 一个请求有 8 个 token，检查 TTFT 125 ms 和 4 token/s。
- B 交付一个 token 后取消，A 在等待中取消，检查 B 的 TTFT 为 125 ms、总 token 数为 1、吞吐为 0.5 token/s、A 的 TTFT 为 `None`。

### 单卡基准的口径

历史单张 H20 基准使用同一个模型实例，先做单请求对照，再预热一轮，最后正式测量三轮。每轮按 B、C、A 立即提交，读到 B(1) 后取消 A、B，C 继续到 `length`。原始事件顺序是：

```text
B(1), C(1), A cancelled, B cancelled,
C(2), C(3), C length
```

历史三轮的汇总：

| 指标 | 历史结果 |
|---|---:|
| 有效 TTFT 样本 | 6 个 |
| 平均 TTFT | 431.498 ms |
| 交付 token 总数 | 12 |
| 总观测窗口 | 1.733984773 s |
| 输出吞吐 | 6.920 token/s |

这些数字是特定 H20、模型快照、输入顺序和拉取方式下的历史记录，不是通用性能保证。使用[基准入口](../../../experiments/compare_single.py#L288)复现：

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single \
  --model-dir "$MODEL_DIR" --max-model-len 14 --compare-service
```

原始纳秒时间戳保存在[验收记录](../../acceptance/v0.9.0-h20.jsonl)，可以重新计算 TTFT、窗口和 token/s。完整 CPU 回归的历史终点为 56 项，服务测试、指标测试和之前版本的回归都应一起执行。

### 对照上游实现

在锁定提交 `13148496` 中，可以对照 `vllm/v1/engine/async_llm.py::generate` 的请求/输出异步路径，以及 `vllm/benchmarks/serve.py` 的吞吐统计。本文的服务是单消费者回环 HTTP，事件是原始 token ID；它没有实现网络断开处理、客户端背压、多租户鉴权或完整文本增量。

[回到本课开头](#问题一http-服务到底包住了什么) · [返回教程目录](../README.md)