# v0.6.0 · 连续批调度：B 提前结束，C 什么时候能补位？

[教程目录](../README.md) · [上一版：固定批处理](../v0.5.0/01-fixed-batch.md) · [调度器源码](../../../mini_vllm/scheduler.py) · [迭代记录](../../../CHANGELOG.md)

假设最多同时运行两条请求。A 还要生成好几个 token，B 刚生成结束符，C 已经在排队。**在本版调度器里，B 在第 3 步末尾交还槽位，C 在第 4 步开始时补位。A 不必停下来，也不用等到 A 完成才处理 C。**

要看懂这件事，先看谁占着槽位，再数每一步调用了几次模型，最后追踪模型读到的历史。全文用同一组 A、B、C，文末另列真机对照。

1. [固定批为什么不能中途补位？](#问题一固定批为什么不能中途补位)
2. [提交请求后，谁决定它何时开始？](#问题二提交请求后谁决定它何时开始)
3. [为什么六个调度步要调用八次模型？](#问题三为什么六个调度步要调用八次模型)
4. [两条请求怎样共享一次解码？](#问题四两条请求怎样共享一次解码)
5. [C 接手槽位，为什么不会读到 B 的历史？](#问题五复用槽位会继承历史吗)
6. [怎样验证调度结果和单跑一致？](#问题六怎样验证调度结果和单跑一致)

## 问题一：固定批为什么不能中途补位？

[上一版的 `generate_batch`](../../../mini_vllm/engine.py#L47) 在调用开始时就拿到了完整的请求列表。假设传入 `[A, B]`，第 0 行一直对应 A，第 1 行一直对应 B。B 提前生成 EOS 后，引擎保留 B 已经生成的 ID，后续输入在这一行放 PAD，给新位置的 mask 追加 0。即使模型继续给这一行打分，引擎也不再往 B 的结果里追加 ID。[提前结束的处理](../v0.5.0/01-fixed-batch.md#问题五一行提前结束怎么办)

如果直接把 PAD 换成 C 的第一个 token，会怎样？缓存的第 1 行还留着 B 的历史，输出列表第 1 项也仍属于 B。只换输入，模型读到的上下文和结果要交给谁都会出错。要让 C 接入，必须把**请求的历史和输出**从**一批里的固定行号**中分离出来。

v0.6.0 保留了原来的固定批接口，另外提供 [`engine.scheduler(capacity=2)`](../../../mini_vllm/engine.py#L32)。这里的一个**槽位**就是运行列表里的一个位置，可以放一个请求。`capacity=2` 限制同时运行的请求数，等待队列里还可以有其他请求。

| 观察点 | 固定批 `generate_batch` | 连续批 `scheduler` |
|---|---|---|
| 谁驱动下一轮 | 引擎内部循环，整批完成后返回 | 调用方每次调用 `step()` 推进一步 |
| 生成上限 | 同一次调用共用一个 `max_new_tokens` | 每次 `submit` 单独指定上限 |
| B 先结束，A 继续 | B 的行占位，当前调用无法再加入 C | B 交还槽位，下一步可以接纳 C |
| 到哪里取结果 | 返回列表与输入顺序一致 | 用 `Request.new_ids` 读取累计结果，用 `Step.tokens` 读取本步结果 |

### 六步时间线

下面沿用[调度测试](../../../tests/unit/test_scheduler.py#L94)的输入。脚本词表里“山”“水”“清”分别是 ID 1、2、3，ID 5 是结束符之一。步号从 1 开始，槽号从 0 开始。

| 请求 | 在哪一步开始前提交 | 提示词 | 最多新增 | 实际新增 ID | 停止原因 |
|---|---:|---|---:|---|---|
| A | 1 | 山 `[1]` | 6 | `[2, 1, 2, 1, 2, 1]` | `length` |
| B | 2 | 水水 `[2, 2]` | 4 | `[2, 5]` | `eos` |
| C | 3 | 清 `[3]` | 2 | `[1, 2]` | `length` |

读表时先看中间两列。它们表示**本步选好成员后、执行模型前**谁在运行。最右一列表示**本步执行完毕后**谁离开。`B → 5` 表示 B 新生成了一个 ID 为 5 的 token。

| 步 | 新提交 | 槽 0 | 槽 1 | 仍在等待 | 本步新增 ID | 步末释放 |
|---:|---|---|---|---|---|---|
| 1 | A | A | 空 | 无 | A → 2 | 无 |
| 2 | B | A | B | 无 | A → 1，B → 2 | 无 |
| 3 | C | A | B | C | A → 2，B → 5 | B 释放槽 1 |
| 4 | 无 | A | C | 无 | A → 1，C → 1 | 无 |
| 5 | 无 | A | C | 无 | A → 2，C → 2 | C 释放槽 1 |
| 6 | 无 | A | 空 | 无 | A → 1 | A 释放槽 0 |

第 3 步刚开始时，调度器还不知道 B 会选中 EOS。等它知道时，本步已经选过一次成员了。**第 3 步结束的一瞬间，槽 1 为空，C 仍在排队。** 直到下一次调用 `step()`，调度器才会再看队列。第 5 步 C 已完成，A 还要再走一步。

## 问题二：提交请求后，谁决定它何时开始？

调用方将一次长循环拆成几次短调用。下面是时间线的前两步，假设 `engine` 使用文末实验里的脚本后端。

```python
s = engine.scheduler(capacity=2)
a = s.submit("A", "山", 6)
assert a.status == "waiting"       # 已排队，还没有执行模型
first = s.step()
assert first.admitted == {"A": 0}  # A 进入槽 0
assert a.new_ids == [2]            # 只生成了一个 token，它的 ID 是 2
b = s.submit("B", "水水", 4)
second = s.step()
assert second.tokens == {"A": 1, "B": 2}
assert a.new_ids == [2, 1]         # 两步的累计结果
```

[`submit`](../../../mini_vllm/scheduler.py#L39) 检查请求 ID、编码提示词、[检查窗口和生成预算](../../../mini_vllm/engine.py#L37)，然后把新建的 `Request` 放到队尾。请求 ID 在同一个调度器内必须是唯一的非空字符串，即使旧请求完成，也不能再次提交同一个 ID。保留返回的 `a`，以后就能直接查看 A 的状态。

[`step()`](../../../mini_vllm/scheduler.py#L61) 是同步调用。只调用 `submit()` 而不调用 `step()`，队列里的请求就不会生成 token。每一步按以下顺序执行。

1. **选成员。** 复制当前槽位表，保留还在运行的请求。按槽号从小到大找空位，按先到先服务（FIFO）的顺序，从等待队首挑选请求。每步只选一次，可以同时填多个空位。
2. **执行模型。** 新请求读提示词，已有缓存的请求继续解码。调度器先把每条请求的新 token 和新缓存放到临时字典 `pending`。
3. **写回结果。** 从队首移走本步接纳的请求，按请求 ID 取回结果、追加 token、检查停止条件，再释放完成请求的槽位。调用方拿到本步的 `Step` 记录。

用第 3 步解读 [`Step` 的五个字段](../../../mini_vllm/scheduler.py#L21)。这里 `tokens` 和 `released` 里都可能出现数字 1，但各字段的单位不同。

| 字段 | 第 3 步的值 | 这个值回答什么问题 |
|---|---|---|
| `admitted` | `{}` | 这一步有谁从队列进入了哪个槽？没有新成员。 |
| `waiting` | `["C"]` | 选完成员后谁还在排队？ |
| `forwards` | `[["A", "B"]]` | 每次模型调用包含哪些请求？内层列表按模型行排列。 |
| `tokens` | `{"A": 2, "B": 5}` | 每条请求这一步新选出的 token ID 是多少？ |
| `released` | `{"B": 1}` | 哪条请求归还了哪个槽？这里的 1 是槽号。 |

一般可以依次观察到 `waiting → running → finished`。如果第一步就遇到 EOS，调用方会直接看到 `finished`。上限为 0 的请求也要排队、占用本步选出的槽位，但它不调用模型，直接以 `length` 结束并在步末归还槽位。

## 问题三：为什么六个调度步要调用八次模型？

一次 `step()` 决定这一轮让谁往前走。一次 `forward` 指后端执行一次 `forward_cached`。每个有生成额度的运行请求在一次成功的调度步中只取一个新 token，至于要调用几次模型，取决于这些请求能否合批。

- **Prefill（首次处理提示词）**：本版对每个没有缓存且额度大于 0 的新请求单独调用一次模型，读完整个提示词并选出第一个新 token。
- **Decode（增量解码）**：本版把已有缓存的请求收集起来，一起调用一次模型。每行只输入这条请求上次选出的 token，接着自己的缓存选下一个。

### 第 2 步和第 3 步都有 A、B，差在哪里？

第 2 步，A 已经读过“山”，只需输入上步生成的“水” `[2]`。B 刚到，需要从空缓存读“水水” `[2,2]`。调度器遍历槽位时先把 A 记入解码列表，遇见 B 就执行它的 prefill，遍历完才统一执行 decode。因此 B 虽然在槽 1，却先调用模型。B 此步已经拿到了第一个 token，下一步才会加入解码列表。

第 3 步，A 和 B 都有缓存，输入都只剩一个 token。两行可以放进同一次调用。下面每对括号代表一次 `forward`，`(A, B)` 表示一个两行的批次。

| 步 | 单独 prefill | 合并后的 decode | `Step.forwards` | 调用次数 | 新增 token 数 |
|---:|---|---|---|---:|---:|
| 1 | (A) | — | `[["A"]]` | 1 | 1 |
| 2 | (B) | (A) | `[["B"], ["A"]]` | 2 | 2 |
| 3 | — | (A, B) | `[["A", "B"]]` | 1 | 2 |
| 4 | (C) | (A) | `[["C"], ["A"]]` | 2 | 2 |
| 5 | — | (A, C) | `[["A", "C"]]` | 1 | 2 |
| 6 | — | (A) | `[["A"]]` | 1 | 1 |
| 合计 | 3 次 | 5 次 | | **8** | **10** |

每一步都可以这样算：需要 prefill 的请求有几条，就先算几次调用。只要还有请求要 decode，再加一次。两个新请求同时入槽时，本版会做两次 prefill。队列和槽位都空时，调用一次 `step()` 会得到 `forwards=[]`。

因此，**6 是调用方推进的步数，8 是这一段调度中的模型调用次数，10 是三条请求实际新增的 token 总数**。B 申请 4 个名额，实际只用了 2 个，其中包含 EOS。把同样三条请求分别单跑要调用 10 次，合批省下的两次分别出现在第 3、5 步。

这个例子能证明 C 可以在 A 结束前开始，也能说明哪些调用合并了。它不能给出加速比。新请求的 prefill 可能拉长当步耗时，组装和拆分缓存也会复制数据。要比较性能，还得测请求等待时间、首个 token 延迟和整体吞吐。[回顾调用次数和耗时的区别](../v0.5.0/01-fixed-batch.md#单步延迟和整体吞吐怎么算)

## 问题四：两条请求怎样共享一次解码？

### 第 3 步，A 和 B 各自读到了什么？

先看 A。第 1 步模型读 `[1]`，选出 2。第 2 步模型再读 `[2]`，选出 1。这时 A 的完整序列是 `[1, 2, 1]`，但缓存只覆盖 `[1, 2]`。**刚选出的 1 已经写进了输出列表，要到第 3 步输入模型后，它才会进入缓存。** [回顾缓存怎样更新](../v0.4.0/01-kv-cache-and-incremental-decoding.md#问题三缓存怎样逐步更新)

B 第 2 步才开始，读完两个提示词 token `[2, 2]` 后选出 2。把两条请求并排放，就得到了第 3 步的模型输入。

| 模型行 | 请求 | 旧缓存覆盖的 ID | 本次输入 `query` | 本次可见的完整历史 | 新选出的 ID |
|---:|---|---|---|---|---:|
| 0 | A | `[1, 2]` | `[1]` | `[1, 2, 1]` | 2 |
| 1 | B | `[2, 2]` | `[2]` | `[2, 2, 2]` | 5 |

[测试后端](../../../tests/unit/test_scheduler.py#L16)用 ID 列表代表历史，方便手算。遇到以 `[2, 2]` 开头、长度恰好为 3 的历史就选 EOS 5，其他情况选 `sum(历史) % 3 + 1`。于是 A 得到 `(1 + 2 + 1) % 3 + 1 = 2`，B 命中结束条件。真实模型则用缓存张量和当前输入计算分数。

[`Scheduler._decode`](../../../mini_vllm/scheduler.py#L49) 按相同的请求顺序排列输入和缓存。下面是其中的关键几行。

```python
lengths = [len(r.prompt_ids) + len(r.new_ids) for r in requests]
width = max(lengths)
queries = [[r.new_ids[-1]] for r in requests]
masks = [[0] * (width - n) + [1] * n for n in lengths]
positions = [[n - 1] for n in lengths]
cache = backend.merge_cache_rows([r.cache for r in requests])
logits, cache = backend.forward_cached(queries, masks, positions, cache)
tokens = last_positions(logits, len(requests), 1).argmax(-1).tolist()
```

第 3 步 `queries = [[1], [2]]`，形状为 `[2, 1]`。脚本后端返回 `[2, 1, 6]` 的 logits。[取每行最后一个输入位置](../../../mini_vllm/execution.py#L10)后得到 `[2, 6]`，沿词表维选出 `[2, 5]`。调度器按同一份成员顺序 `[A, B]` 拆分缓存，把两份结果分别交给 A 和 B。两条请求共享一次计算，各自只能看见自己的历史。

### 第 5 步，A 和 C 的历史长度不同怎么办？

第 3 步两行刚好等长。换到第 5 步，A 已生成 4 个 token，C 只生成了 1 个。两行的 `query` 恰好都是 `[1]`。此时最能看出缓存和位置的区别。

| 进入第 5 步时 | A | C |
|---|---|---|
| 提示词 + 已生成 ID | `[1] + [2, 1, 2, 1]` | `[3] + [1]` |
| 有效长度 `n`，含本次输入 | 5 | 2 |
| 旧缓存覆盖的 ID | `[1, 2, 1, 2]` | `[3]` |
| 本次输入的逻辑位置 `n - 1` | 4 | 1 |
| `attention_mask` | `[1, 1, 1, 1, 1]` | `[0, 0, 0, 1, 1]` |
| 本轮结束时选出的 ID | 2 | 2 |

两行各输入一个 token，为什么 mask 有五列？因为 query 只描述本次新输入，mask 要覆盖能参与注意力计算的旧缓存和本次输入。下面用 ID 标记真实 K/V 张量所对应的位置，`·` 表示补齐的列。

```text
物理列号       0   1   2   3  │ 4
              旧 KV 缓存      │ 本次输入
A             1   2   1   2  │ 1     逻辑位置 4
C             ·   ·   ·   3  │ 1     逻辑位置 1
C 的 mask     0   0   0   1  │ 1
```

C 的新 token 虽然落在物理列 4，它前面只有一个有效 token。把位置写成 4，会让模型把它当成第 5 个 token。这里要传 `position_ids = [[4], [1]]`。脚本后端会检查位置和 mask，但它用列表记录有效历史，不会真的创建这些补齐的 KV 张量。

### 真实缓存怎样组行、拆行？

[真实后端](../../../mini_vllm/transformers_backend.py#L45)把缓存作为 `past_key_values` 交给模型。[缓存适配器](../../../mini_vllm/cache_rows.py#L11)支持本项目锁定版本中由普通 `DynamicLayer` 组成的 `DynamicCache` 和 Qwen 的 `Qwen3_5MoeDynamicCache`。以第 5 步为例，适配器按状态的含义分别处理。

| 状态 | 调用前怎样合并 | 调用后怎样拆回 |
|---|---|---|
| 注意力 K/V，沿序列轴保留各位置 | A 有 4 个旧位置，C 有 1 个。给 C 左补 3 列，再沿批维拼接 | 追加当前输入后，A 取最右 5 列，C 取最右 2 列 |
| 卷积状态 `conv_states` 和递推状态 `recurrent_states` | 每条请求各有自己的状态，按 A、C 的顺序沿批维拼接 | 各取对应行，保留状态本身的形状 |

卷积窗口和递推状态的大小由模型决定，不能照着提示词长度给它们补三列。[拆行时的 `clone()`](../../../mini_vllm/cache_rows.py#L43) 让每条请求持有独立存储。代价是每轮都要组装并复制稠密缓存，历史越长，要复制的 K/V 通常越多。本版尚未采用分页 KV。

## 问题五：复用槽位会继承历史吗？

**C 只接手槽 1。** B 的 `Request` 仍保存结果 `[2, 5]` 和停止原因 `eos`。C 有自己的 `Request`，首次调用模型时只传自己的提示词 `[3]` 和 `cache=None`。

### 第 3 步末尾到第 5 步，槽 1 发生了什么？

```text
第 3 步执行中    槽 0 = A    槽 1 = B     等待队列 [C]    一次 decode(A, B)
第 3 步返回后    槽 0 = A    槽 1 = 空    等待队列 [C]    B.cache = None
第 4 步选人后    槽 0 = A    槽 1 = C     本步无人待排    先 prefill(C)，再 decode(A)
第 5 步执行中    槽 0 = A    槽 1 = C     本步无人待排    一次 decode(A, C)
```

这里有三种编号。**请求 ID** 标识结果属于谁，**槽号** 表示占用哪个运行位置，**模型行号** 只在本次调用内有效。第 4 步 C 在槽 1，单独 prefill 时是第 0 行。随后 A 单独 decode 也是第 0 行。第 5 步合批，C 才出现在第 1 行。把槽号直接用作模型行号，第 4 步就会访问不存在的行。

[步末写回](../../../mini_vllm/scheduler.py#L104)时先保存新 ID，再检查 EOS，只有尚未停止时才检查长度上限。因此最后一个名额恰好生成 EOS，停止原因仍是 `eos`。接下来执行这几行。

```python
if request.stop_reason is not None:
    request.status = "finished"
    request.cache = None
    slots[index] = None
    released[rid] = index
```

清除 `request.cache` 表示这个请求不再持有缓存引用。模型权重仍然驻留，PyTorch 分配器也可能保留显存。不能根据归还了一个槽位就推断显存监控会立即下降。

### 同一步里，B 已经算完，A 却失败了怎么办？

回到第 2 步。假设 B 的 prefill 已算出 2，接着 A 在拆分解码缓存时抛出异常。如果此时已经给 B 追加了 2，重试就可能让 B 多走一步。

[`step()` 的执行阶段](../../../mini_vllm/scheduler.py#L74)先用临时槽位表和独立组装的解码缓存，把结果放在 `pending`。所有调用成功后才真正从队列移除 B 并更新请求。这个故障发生在写回之前，所以 A 仍只有第 1 步的输出 `[2]`，B 仍在等待。重试要重算 B 的 prefill，成功后 A 和 B 各追加一个 token。[失败重试测试](../../../tests/unit/test_scheduler.py#L114)验证的是这一处故障，已经发生的模型调用仍然计入实际开销。

## 问题六：怎样验证调度结果和单跑一致？

### 实验一：跑完六步，核对模型实际读到的历史

在仓库根目录用 Python 3.10 或更高版本运行下面的完整代码块。只需 NumPy，无需模型权重。它调用项目里的 `Engine` 和 `Scheduler`，用简化的脚本后端代替真实模型。后端的选词规则与 [`HistoryBackend`](../../../tests/unit/test_scheduler.py#L16) 一致，额外记录每次调用的输入、位置和 mask。

```python
from runpy import run_path
import numpy as np
from mini_vllm import load_model

ScriptedBackend = run_path("tests/unit/test_generate.py")["ScriptedBackend"]

class DemoBackend(ScriptedBackend):
    @staticmethod
    def merge_cache_rows(caches):
        return [cache[0].copy() for cache in caches]

    @staticmethod
    def split_cache_rows(cache, lengths):
        assert [len(row) for row in cache] == lengths
        return [[row.copy()] for row in cache]

    def forward_cached(self, ids, masks, positions, cache):
        rows = [[] for _ in ids] if cache is None else cache
        scores = np.zeros((len(ids), len(ids[0]), 6))
        for i, (row, query) in enumerate(zip(rows, ids, strict=True)):
            start = len(row)
            row.extend(query)
            assert positions[i] == list(range(start, len(row)))
            assert masks[i] == [0] * (len(masks[i]) - len(row)) + [1] * len(row)
            token = 5 if row[:2] == [2, 2] and len(row) == 3 else sum(row) % 3 + 1
            scores[i, -1, token] = 1
        self.calls.append((cache is None, ids, positions, masks, rows))
        return scores, rows

backend = DemoBackend([])
engine = load_model(None, backend=backend)
s = engine.scheduler(capacity=2)
specs = [("A", "山", 6), ("B", "水水", 4), ("C", "清", 2)]
requests, events = {}, []
for step in range(1, 7):
    if step <= 3:
        rid, prompt, limit = specs[step - 1]
        requests[rid] = s.submit(rid, prompt, limit)
    before = len(backend.calls)
    event = s.step()
    events.append(event)
    assert len(backend.calls) - before == len(event.forwards)
    print(step, event.forwards, event.tokens, event.waiting, event.released)
    if step == 3:
        assert backend.calls[-1][-1] == [[1, 2, 1], [2, 2, 2]]
        assert requests["B"].cache is None and s.slots[1] is None
        assert event.waiting == ["C"] and requests["C"].status == "waiting"
    if step == 4:
        assert event.admitted == {"C": 1}
        assert backend.calls[before][:2] == (True, [[3]])
    if step == 5:
        assert backend.calls[-1][1:4] == (
            [[1], [1]], [[4], [1]], [[1, 1, 1, 1, 1], [0, 0, 0, 1, 1]])

assert s.slots == [None, None]
print("步数、调用次数、实际新增数", len(events), len(backend.calls),
      sum(len(e.tokens) for e in events))
```

每行依次打印步号、模型调用分组、新增 ID、仍在等待的请求、释放的槽位。对照[六步时间线](#六步时间线)，第 3 行同时出现 `['C']` 和 `{'B': 1}`，第 4 行才第一次出现 C 的模型调用。

```text
1 [['A']] {'A': 2} [] {}
2 [['B'], ['A']] {'A': 1, 'B': 2} [] {}
3 [['A', 'B']] {'A': 2, 'B': 5} ['C'] {'B': 1}
4 [['C'], ['A']] {'A': 1, 'C': 1} [] {}
5 [['A', 'C']] {'A': 2, 'C': 2} [] {'C': 1}
6 [['A']] {'A': 1} [] {'A': 0}
步数、调用次数、实际新增数 6 8 10
```

### 实验二：逐条单跑，再试一次失败重试

在实验一的同一 Python 会话中继续运行。单跑使用新的后端计数，避免把基准调用混进前面的 8 次。单跑对照比较原始 ID 和停止原因，能发现解码时被过滤掉的 EOS 差异。

```python
from unittest.mock import patch

single = DemoBackend([])
reference = load_model(None, backend=single)
for rid, prompt, limit in specs:
    ref = reference._generate_ids(*single.encode(prompt), limit)
    r = requests[rid]
    assert (r.new_ids, r.stop_reason) == (ref.new_ids, ref.stop_reason)
    assert r.status == "finished" and r.cache is None
    print(rid, r.new_ids, r.stop_reason)
assert len(single.calls) == 10

retry = DemoBackend([])
s2 = load_model(None, backend=retry).scheduler(2)
a = s2.submit("A", "山", 6)
s2.step()
b = s2.submit("B", "水水", 4)
with patch.object(retry, "split_cache_rows", side_effect=RuntimeError("拆行失败")):
    try:
        s2.step()
    except RuntimeError as error:
        assert str(error) == "拆行失败"
    else:
        raise AssertionError("预期的故障没有发生")
assert a.new_ids == [2] and a.cache == [[1]]
assert b.new_ids == [] and b.status == "waiting" and list(s2.waiting) == [b]
assert s2.step().tokens == {"A": 1, "B": 2}
print("重试后", a.new_ids, b.new_ids)
```

```text
A [2, 1, 2, 1, 2, 1] length
B [2, 5] eos
C [1, 2] length
重试后 [2, 1] [2]
```

还可以把实验一中的 B 上限从 4 改成 2。第 3 步既达到上限又遇到 EOS，实际新增仍是 `[2, 5]`。重新运行两个实验，B 的停止原因应当仍是 `eos`。

### CPU 回归和源码索引

两个实验只验证调度行为。要检查真实缓存的张量形状、存储独立性和模型输出，请使用[项目测试环境](../v0.1.0/02-test-environment.md)及[锁定依赖](../../../requirements.txt)。以下命令在 Linux 的项目虚拟环境中执行，第一条只收集 7 项调度测试，第二条覆盖本版全部 37 项，已包含前 7 项。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_scheduler.py -v
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

| 想核对的行为 | 对应测试 |
|---|---|
| 请求从等待到完成，空闲步不调用模型 | [单请求边界](../../../tests/unit/test_scheduler.py#L51) |
| 非法容量、重复 ID、超预算与零额度 | [参数校验](../../../tests/unit/test_scheduler.py#L65) |
| 第 3 步实际只有一次调用，而且两行历史正确 | [后到请求共享 decode](../../../tests/unit/test_scheduler.py#L76) |
| B 只释放一次，C 从空缓存开始，A 没有断步 | [槽位复用](../../../tests/unit/test_scheduler.py#L94) |
| 拆行失败后重试，旧缓存和输出完整 | [失败重试](../../../tests/unit/test_scheduler.py#L114) |
| 长度 3 和 1 的两行合并再拆开，K/V、卷积、递推状态的值和存储均符合预期 | [混合缓存往返](../../../tests/unit/test_scheduler.py#L124) |
| 在同一个微型 GPT-2 上比较调度与单跑的新增 ID 和停止原因 | [真实模型的动态行](../../../tests/unit/test_scheduler.py#L144) |

版本开发时从 `624dfde` 的 30 项测试起步，依次在 `d2ad0d5`、`256c695`、`3abbcc6` 增加请求状态、共享解码、完成退出。最后的 Windows / Python 3.12.10 和 Linux / Python 3.10.12 各通过 37 项。各阶段结果见[历史验收记录](../../../CHANGELOG.md)。

### 单卡对照与历史结果

[真机脚本](../../../experiments/compare_schedule.py#L8)沿用相同的提交顺序和槽位容量，改用英文提示词，并把 B 的上限设成 2，确保它在第 3 步用完额度。下面是历史单张 H20 的结果。**脚本实验里的 B 遇到 EOS，真机记录里的 B 用完了额度。** 两者退出时刻相同，停止原因不同。

| 请求 | 固定输入 ID | 单跑与连续批的新增 ID | 停止原因 |
|---|---|---|---|
| A | `760,1118,7810,9944,4947,513` | `220,17,11,220,18,11` | `length` |
| B | `760,1118,7810` | `3665,314` | `length` |
| C | `760,1118` | `3065,567` | `length` |

模型调用钩子记录了第 3 步的 `query = [[17], [3665]]`，位置为 `[[7], [3]]`。第 4 步先以空缓存读 C 的 `[[760, 1118]]`，位置为 `[[0, 1]]`，再让 A 输入 `[[11]]`，位置为 `[[8]]`。第 5 步共同输入 `[[220], [3065]]`，位置为 `[[9], [2]]`。调度阶段共 8 次调用，基准单跑和其他对照另计。

复现时，`MODEL_DIR` 指向已有的 Qwen3.6-35B-A3B 本地快照，`ALLOCATED_GPU_UUID` 指向已分配的单张 GPU。在项目根目录执行[对照入口](../../../experiments/compare_single.py#L280)。

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-schedule
```

历史快照的权重索引和 `tokenizer.json` 的 SHA-256 前缀分别为 `41b9356101eb`、`5f9e4d4901a9`，26 个分片共 71,903,776,776 字节。启动前可用显存为 102,023,102,464 字节。两条路径共用同一个 eval 模型、原生 BF16 权重和贪心选词，均开启缓存。包含基准单跑的对照阶段峰值 allocated / reserved 为 70,639,184,896 / 72,756,494,336 字节。

### 对照上游源码

对读 vLLM 固定提交 `13148496` 时，可以沿 `vllm/v1/core/sched/scheduler.py` 的 `schedule`、`_update_request_with_output` 和 `_free_request` 依次看成员选择、结果写回和资源归还。再到 `vllm/v1/worker/gpu/states.py` 看 `req_id_to_index` 与 `remove_request` 如何管理请求和索引。本文的调用次数、FIFO 规则和稠密缓存复制方式都针对本项目 v0.6.0。

[返回六步时间线](#六步时间线) · [返回教程目录](../README.md)
