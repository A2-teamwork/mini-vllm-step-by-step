# 后到的 B 怎样与 A 共享一次 decode？

[教程目录](../README.md) · v0.6.0 · 第 10 课　|　[源码：Scheduler._decode](../../../mini_vllm/scheduler.py#L103) · [对应测试](../../../tests/unit/test_scheduler.py#L76)

[合并缓存](#第-3-步的两行来自哪里) · [推导位置](#从请求长度推导-mask-和位置) · [验证行序](#复现与反例)

[上一课](01-request-state.md)已经能在两个调度步之间提交请求。沿用事件表，第 2 步开始时 A 已生成 2，而 B 刚带着“水水”到达。此时 A 有缓存、B 需要 prefill。调度器先让 B 单独处理 prompt，再让 A 做自己的 decode。到第 3 步，两边都有缓存，各自只需送入一个新 token。

## 第 3 步的两行来自哪里

以下时序图把上版的单请求缓存接入同一次模型调用。槽位、模型行号和请求 ID 各有自己的用途。模型行号只在本次 forward 内有效，返回时用同一份成员列表把结果交还给 A 和 B。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant R as 请求缓存适配器
    participant M as forward_cached
    S->>R: 按 A、B 顺序收集各自已提交的缓存
    R-->>S: 组装两行缓存
    S->>M: query 为 [[1],[2]]，每行位置均为 2
    M-->>S: logits [2,1,6] 与两行更新后的缓存
    S->>R: 按各自真实长度拆行
    R-->>S: A、B 的缓存分别写回
```

CPU 脚本中，A 的旧缓存覆盖 `[1,2]`，等待输入的是上一轮选出的 1。B 的旧缓存覆盖 `[2,2]`，等待输入的是 2。模型实际读到的两条有效历史是 `[1,2,1]` 和 `[2,2,2]`。脚本依赖整条历史选词，A 得到 2，B 遇到 EOS 5。如果交换缓存行，query 本身仍然长得对，历史断言会立刻失败。

## 从请求长度推导 mask 和位置

`Scheduler._decode` 先算每行的 `n = len(prompt_ids) + len(new_ids)`。缓存覆盖前 n−1 个逻辑位置，最后选出的 token 占位置 n−1，等待本轮 forward。把不同长度的 KV 左侧补齐到同一宽度时，mask 的右侧必须恰有 n 个 1。下面是共享调用处的源码节选。[调度器](../../../mini_vllm/scheduler.py)

```python
queries = [[r.new_ids[-1]] for r in requests]
masks = [[0] * (width - n) + [1] * n for n in lengths]
positions = [[n - 1] for n in lengths]
cache = backend.merge_cache_rows([r.cache for r in requests])
logits, cache = backend.forward_cached(queries, masks, positions, cache)
tokens = last_positions(logits, len(requests), 1).argmax(-1).tolist()
```

单卡样例的第 3 步让这个差异更明显。A、B 的有效长度是 8、4，query 都只有一个 token，逻辑位置分别为 7、3。物理 KV 长度统一为 7，短行用 `00001111` 覆盖本次完整上下文。只要误把物理宽度用作短行位置，B 就会拿到位置 7。

**缓存为什么需要两种复制方式？** 在锁定的 Transformers 5.3.0 源码中，`Qwen3_5MoeDynamicCache.update` 沿序列维追加注意力的 K/V。`reorder_cache` 同时按批维移动注意力、卷积和递推状态。历史 token 可以在 K/V 的序列轴对齐，而线性注意力的递推状态已经汇总此前输入，只需沿批维排列。`cache_rows.py` 因此将 `key_cache/value_cache` 左填充，只对 `conv_states/recurrent_states` 拼行。拆回时按每行有效长度裁去 KV 的左侧 padding，并为返回的状态分配独立存储。[适配器](../../../mini_vllm/cache_rows.py)

**收益与代价。** A、B 的两次单行 decode 合成一次双行 forward，A 的既有前缀继续使用原有模型状态。每次组行和拆行需要复制稠密张量，开销随活跃请求的 KV 长度增长。本版覆盖锁定依赖中的普通全注意力 DynamicCache 和目标 Qwen 混合缓存。上游 vLLM 的 `vllm/v1/worker/gpu/states.py` 维护 `req_id_to_index`，runner 通过本轮索引寻找持久请求状态。本课复用按 ID 归属状态的逻辑，物理存储采用稠密复制。

## 复现与反例

起点为上一课提交 `d2ad0d5`。沿用[项目测试环境](../v0.1.0/02-test-environment.md)和 `requirements.txt`。Windows / Python 3.12.10 在本课提交实测完整 CPU 回归 34 项通过。在本课对应的历史提交上，以下命令收集 4 项调度测试；在 v0.6.0 终点和 v1.0.0 分支上会收集 7 项。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_scheduler.py -v
```

`test_late_arrival_shares_real_decode_call` 同时检查 `third.forwards == [["A","B"]]` 和后端一次调用收到的两条完整历史，再将 A、B 的最终输出与单独运行比较。`test_hybrid_cache_roundtrip` 用长度 3、1 的两行给四类缓存填入不同值，合并再拆开，逐张量检查值与独立存储。试着仅交换递推状态的行序：注意力 K/V 的断言仍可通过，递推状态断言会失败。[具体断言](../../../tests/unit/test_scheduler.py)

---

[上一课：09 请求入队与调度步](01-request-state.md) · [教程目录](../README.md) · [下一课：11 运行槽复用](03-slot-reuse.md)
