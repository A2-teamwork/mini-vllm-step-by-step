# v0.8.0 · 流式输出与取消：模型算出 token 后，调用方什么时候能看到？

[教程目录](../README.md) · [上一版：分块 KV 缓存](../v0.7.0/01-paged-kv-cache.md) · [源码：调度器](../../../mini_vllm/scheduler.py) · [迭代记录](../../../CHANGELOG.md)

先把三个时刻分开：

```text
模型算出候选 token  →  调度器提交 token  →  调用方读取事件
```

本版的流式接口只在第二个时刻产生事件。模型已经算出但还没提交的 token，调用方看不到；调度器已经提交的 token，即使调用方暂时不读取，也不能再取消掉。

全文只回答一个主线问题：**B 生成到一半时，调用方怎样读到它的 token；读到后取消它，C 又何时接手资源？**

1. [先看结果：事件和请求状态如何变化？](#问题一先看结果事件和请求状态如何变化)
2. [一个 token 从模型到调用方经过什么？](#问题二一个-token-从模型到调用方经过什么)
3. [取消一个请求时，哪些东西被保留或释放？](#问题三取消一个请求时哪些东西被保留或释放)
4. [模型正在计算时取消，最后一个 token 算不算？](#问题四模型正在计算时取消最后一个-token-算不算)
5. [为什么事件顺序要由提交锁决定？](#问题五为什么事件顺序要由提交锁决定)
6. [怎样验证流式输出、取消和资源复用？](#问题六怎样验证流式输出取消和资源复用)

## 问题一：先看结果：事件和请求状态如何变化？

先不看线程，也不看块池。使用两个运行槽，让 B 和 C 自然生成。脚本后端规定 B 的第二个新增 ID 是 EOS 5，C 需要三个 token 才达到上限。

```text
第 1 步：模型执行 B、C
提交事件：B 的第 1 个 token、C 的第 1 个 token

第 2 步：模型执行 B、C
提交事件：B 的第 2 个 token、B finished(eos)、C 的第 2 个 token

第 3 步：模型执行 C
提交事件：C 的第 3 个 token、C finished(length)
```

把一个请求的事件单独收集起来：

```text
B：TokenEvent(index=1, token_id=2)
    TokenEvent(index=2, token_id=5)
    FinishedEvent(reason="eos")

C：TokenEvent(index=1, token_id=1)
    TokenEvent(index=2, token_id=2)
    TokenEvent(index=3, token_id=1)
    FinishedEvent(reason="length")
```

B 的 `new_ids` 是 `[2, 5]`。EOS 仍然是一个真实新增 token，有自己的序号 2；如果 tokenizer 解码时过滤特殊 token，最终显示的文字可能不包含它，但流式事件不会把它从原始 ID 中删掉。

`FinishedEvent` 不是 token。它告诉调用方这个请求以后不会再产生 token。达到额度的原因是 `length`，选出 EOS 的原因是 `eos`。如果最后一步既达到额度又选中 EOS，EOS 优先。

## 问题二：一个 token 从模型到调用方经过什么？

### 三个对象分别负责什么？

| 对象 | 保存什么 | 什么时候变化 |
|---|---|---|
| `pending` | 模型刚算出的候选 token 和新缓存 | forward 返回后、提交前 |
| `Request` | 已提交的 `new_ids`、状态、停止原因和缓存引用 | 提交阶段更新 |
| `Step.events` | 本次提交要交给调用方的事件 | 提交阶段创建 |

模型 forward 不直接修改 `Request.new_ids`。`Scheduler._step()` 先把结果放在 `pending`，最后在提交锁内执行 `_commit()`。

```python
# 模型结果先留在 pending
pending[request.request_id] = token, cache

# 提交时才成为可见输出
request.cache = cache
tokens[rid] = token
request.new_ids.append(token)
events.append(TokenEvent(rid, len(request.new_ids), token))
```

所以“模型选中了 token”和“用户收到了 token”不是同一件事。这样做有两个好处：

1. 一个调度步中所有请求的模型结果先准备好，再统一写回，结果不会交付一半就改变槽位和缓存归属。
2. 如果模型执行或缓存拆分失败，旧的 `Request` 状态还没有追加这个 token，可以安全重试，不会重复交付。

### `stream()` 怎样把整步事件逐个交给调用方？

[`Scheduler.stream()`](../../../mini_vllm/scheduler.py#L66) 只是不断执行 `step()`，再展开每个 `Step.events`。

```python
s = engine.scheduler(2)
b = s.submit("B", "水水", 4)
s.submit("C", "清", 3)

for event in s.stream():
    if isinstance(event, TokenEvent):
        print(event.request_id, event.index, event.token_id)
    else:
        print(event.request_id, "finished", event.reason)
```

第一次 `next()` 会驱动完整的第 1 个调度步，之后按该步的事件顺序返回。消费者如果在一个 token 后暂停，剩余事件仍保存在本次 `Step` 的迭代器中；下一次继续迭代时先拿到剩余事件，然后才会启动下一步。它不是后台线程自动不断生成的推送队列。

零额度请求不执行模型，仍会产生一个终止事件：

```text
submit("A", "山", 0)
stream() → FinishedEvent("A", "length")
```

### 同一个请求的序号为什么从 1 开始？

`TokenEvent.index` 取追加后的 `len(request.new_ids)`。每个请求各自计数，所以交错事件仍能按请求恢复原顺序。

```text
全局事件顺序：B(1), C(1), B(2), B finished, C(2), C(3), C finished
B 的序号：    1       2
C 的序号：           1       2    3
```

## 问题三：取消一个请求时，哪些东西被保留或释放？

沿用 v0.7.0 的分页 KV。现在有一个运行槽、两个物理块，每块两个位置。依次提交 B、A、C：

```text
B：提示词“水水”，最多 3 个新增 token
A：提示词“山”，最多 2 个新增 token
C：提示词“清”，最多 3 个新增 token
```

第 1 步只能接纳 B。B 产生第一个 token 后：

```text
B.new_ids = [b1]
B.status = "running"
B.cache ≠ None
槽 0 = B
B 的块表 = [0]
等待队列 = [A, C]
```

调用方此时取消 A 和 B：

```python
s.cancel("A")  # True：第一次登记取消意图
s.cancel("B")  # True：第一次登记取消意图
s.cancel("B")  # False：重复登记
```

`cancel()` 只登记请求 ID，不在调用方线程直接清理缓存。下一次 `step()` 到提交阶段才统一处理：

```text
A：仍在 waiting，没有执行模型
   → 产生 FinishedEvent("A", "cancelled")
   → 没有 new_ids

B：已经交付 [b1]
   → 保留 B.new_ids = [b1]
   → 产生 FinishedEvent("B", "cancelled")
   → 清除 B.cache
   → 释放 B 的运行槽
   → 释放 B 的物理块

C：仍在 waiting
   → 不能在同一个取消提交步骤中接手
   → 下一次 step() 才进入槽 0
```

取消不会撤销已经交付的 token。它只阻止请求继续产生 token。资源释放也不是物理清零：

- 运行槽表中的 B 变成 `None`。
- B 的 `PagedKV` 块表被删除，块号回到空闲队列。
- B 的 `cache` 引用被清除。
- B 已有的 `new_ids` 和 `stop_reason="cancelled"` 保留给调用方。
- 模型权重不会因为一个请求取消而卸载。

同一个提交阶段中，A 和 B 可以同时产生两个 `FinishedEvent`，但 B 只释放一次资源。`_live` 集合移除请求后，再次取消返回 `False`。

## 问题四：模型正在计算时取消，最后一个 token 算不算？

这是本版最容易混淆的时序。把一次模型调用拆成四个点：

```text
① 选成员
② forward 计算候选
③ cancel() 登记取消意图
④ _commit() 把候选变成事件
```

取消是否生效，取决于它和第 ④ 步谁先拿到提交锁，而不是取决于它和第 ② 步谁先开始。

### 情形 A：取消先登记

```text
forward 已经算出 B 的候选
cancel("B") 先拿到提交锁，返回 True
_commit() 看到 B 在 _cancelled
```

结果：

```text
B.new_ids：不追加本轮候选
事件：FinishedEvent("B", "cancelled")
资源：释放一次
```

这次 forward 已经发生，计算成本不能撤回，但候选 token 没有交付。

### 情形 B：自然完成先提交

```text
_commit() 先拿到提交锁
追加最后一个 token
设置 stop_reason = "eos" 或 "length"
生成 TokenEvent，再生成 FinishedEvent
之后 cancel("B") 返回 False
```

结果：最后一个 token 和原来的自然终止原因都保留。调用方还没有从迭代器取走事件，不影响“已经提交”的事实。

### 一个具体的竞争表

| 先拿到提交锁的操作 | `new_ids` | 终止事件 | 后续 `cancel()` |
|---|---|---|---|
| 取消 | 保留此前已提交的 ID | `cancelled` | `False` |
| 自然提交 EOS | 包含 EOS | `eos` | `False` |
| 自然提交并达到额度 | 包含最后普通 token | `length` | `False` |

测试用同步事件暂停后端，不靠猜测 forward 需要多少毫秒。这样可以稳定复现两种顺序。[竞争测试](../../../tests/unit/test_cancel.py#L65)

## 问题五：为什么事件顺序要由提交锁决定？

### `step()` 锁和提交锁不是一回事

调度器有两把锁：

```python
self._step_lock = Lock()    # 同一时刻只有一个 step 执行
self._commit_lock = Lock()  # submit、cancel、commit 修改请求状态时互斥
```

`step()` 整体串行，避免两个模型步骤同时改槽位和块表。但模型 forward 期间不持有 `_commit_lock`，所以调用方可以在 forward 进行时调用 `cancel()`。forward 返回后，`_commit()` 再拿提交锁，读取此刻的取消集合，决定候选是否提交。

```text
step()：拿 step_lock
  ├─ 选成员
  ├─ 释放 commit_lock，执行 forward
  └─ 拿 commit_lock，统一提交或取消

cancel()：拿 commit_lock
  └─ 把 request_id 放入 _cancelled
```

如果取消请求直接改写 `Request.status`，模型线程可能同时看到一半更新的状态：token 已经追加，资源却还没释放；或者资源先释放，缓存还在写。现在调用方只登记意图，提交线程在一个临界区中完成“决定输出、设置原因、清缓存、释放资源、生成事件”。

### 等待中的请求和运行中的请求有什么不同？

| 取消对象 | 是否执行过模型 | 是否有 `new_ids` | 资源处理 |
|---|---:|---:|---|
| waiting 中的 A | 否 | 空 | 从等待队列移除，产生 cancelled 事件 |
| running 中的 B | 是 | 保留已提交前缀 | 清缓存、归还槽和物理块 |
| 已 finished 的 B | 不再执行 | 不变 | 不重复释放，`cancel()` 返回 False |

C 只能在 B 的取消提交完成后、下一次成员选择时接入。取消步骤本身不会“边清理边补位”，这是和 v0.6.0 连续批步边界相同的规则。

## 问题六：怎样验证流式输出、取消和资源复用？

### CPU 必验

在[项目虚拟环境](../v0.1.0/02-test-environment.md)中安装锁定依赖，从仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p 'test_stream.py' -v
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p 'test_cancel.py' -v
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

| 验证项 | 测试 |
|---|---|
| 首个 token 在请求完成前交付；B、C 的序号各自连续；EOS 后有终止事件 | [流式事件](../../../tests/unit/test_stream.py#L8) |
| 零额度只产生终止事件，不调用模型 | [零额度](../../../tests/unit/test_stream.py#L33) |
| waiting 的 A 和 running 的 B 同时取消；C 下一步复用槽和块 | [取消与复用](../../../tests/unit/test_cancel.py#L28) |
| 取消 FIFO 队首后，后面的 C 可以被选入 | [跳过取消请求](../../../tests/unit/test_cancel.py#L56) |
| 候选生成后、提交前取消：候选不交付，资源只释放一次 | [取消竞争](../../../tests/unit/test_cancel.py#L65) |
| 提交先发生：EOS 或 length 原因不被迟到的取消改写 | [迟到取消](../../../tests/unit/test_cancel.py#L108) |

本版从 v0.7.0 的 46 项 CPU 回归起步，流式事件增加 2 项、取消增加 2 项、提交顺序增加 2 项，最终 CPU 回归为 52 项。测试使用同步事件固定竞争先后，不用 sleep 猜时序。

### 单卡复现

下面是历史单张 H20 的复现命令。脚本在同一个模型实例上比较独立生成、交错流式生成和取消后的容量复用：

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-stream
```

B 的输入 ID 是 `[760,1118,7810]`，流式新增 ID 为 `[3665,314,264]`；C 的输入 ID 是 `[760,1118]`，流式新增 ID 为 `[3065,567,1144]`。两个请求的每个 token、序号和 `length` 终止事件都与独立运行一致。

取消回放增加等待中的 A，使用一个运行槽和三个物理块。第 1 步 B 交付第一个 token；下一步 A 和 B 取消，C 从下一步开始取得空出的槽和块，最终输出与独立运行一致。整个取消回放执行四次实际 forward，最后一次空闲 `step()` 不产生事件。[验收脚本](../../../experiments/compare_stream.py) · [历史记录](../../../CHANGELOG.md)

### 对照 vLLM 的实现位置

在锁定提交 `13148496` 中，可以对照 `vllm/v1/core/sched/scheduler.py` 的 `finish_requests` 查看请求终结和资源释放，再对照 `vllm/v1/engine/output_processor.py` 的 DELTA 输出处理。本文的事件是本项目在 `Scheduler._commit()` 生成的原始 token ID 事件，不等同于完整文本增量，也没有处理网络连接断开、客户端背压或多租户鉴权。

[回到本版开头](#问题一先看结果事件和请求状态如何变化) · [返回教程目录](../README.md)