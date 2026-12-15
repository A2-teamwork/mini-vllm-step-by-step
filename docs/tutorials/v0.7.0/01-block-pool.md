# A 继续生成时，哪些物理块可以交给 C？

[教程目录](../README.md) · v0.7.0 · 第 12 课　|　[源码：BlockPool.ensure](../../../mini_vllm/block_pool.py#L20) · [对应测试](../../../tests/unit/test_block_pool.py#L12)

[三块池轨迹](#沿用-abc-的步边界) · [所有权](#谁改变所有权) · [运行测试](#基线与复现)

[上一版](../v0.6.0/03-slot-reuse.md)已经能让 B 提前退出、C 接替运行槽。槽位只决定这一时刻谁在运行。长请求可能占多个 KV 块，换一个槽号无法描述这些数据的位置。本课给每个请求增加一张按逻辑顺序排列的物理块表。

## 沿用 A/B/C 的步边界

三课都用三个物理块，每块放两个 token。A 的 prompt 长 1、生成额度 4，B 的 prompt 长 1、额度 2，C 的 prompt 长 1、额度 2。先手算逐操作状态，最后一课会让模型按这条时间线运行。长度指已处理的输入位置，最新选出的 token 会在下一次 forward 才写入 KV。

| 操作 | A 表／有效长度 | B 或 C 表／有效长度 | 空闲块数 |
|---|---|---|---:|
| A prefill | [0]／1 | — | 2 |
| B prefill，A 处理位置 1 | [0]／2 | B [1]／1 | 1 |
| A 处理位置 2，B 处理位置 1 | [0,2]／3 | B [1]／2 | 0 |
| B 结束并归还 | [0,2]／3 | — | 1 |
| C prefill，A 处理位置 3 | [0,2]／4 | C [1]／1 | 0 |
| 两者都归还 | — | — | 3 |

第 4 步结束时 A 释放块 0、2，第 5 步 C 完成并释放块 1。底层所有权测试直接让 B 先归还，C 取得块 1，此时 A 的表仍是 [0,2]。运行槽和物理块是两种独立资源。

## 谁改变所有权

流向图从左到右读，编号来自同一个池。每个已分配编号只出现在一个请求的表中。

```mermaid
flowchart LR
    F["空闲块队列"] -->|ensure 按需取块| A["A 的逻辑块表 0、2"]
    F --> B["B 的逻辑块表 1"]
    B -->|release| F
    F -->|复用 1| C["C 的逻辑块表 1"]
```

在 `BlockPool.ensure` 中，已有 n 个 token 需要 ⌈n/S⌉ 个块，S 为块长。申请的单位是补足整张表所需的块数。先检查全部余量，再依次取号。下面是该函数节选。[块池](../../../mini_vllm/block_pool.py)

```python
extra = needed - len(current)
if extra > len(self.free):
    return False
if extra > 0:
    self.tables[request_id] = current + tuple(self.free.popleft() for _ in range(extra))
```

归还时先 `pop(request_id, ())` 再将取出的块放回空闲队列。重复归还得到空元组。测试每次操作后把所有表和空闲队列拼起来，同 `range(num_blocks)` 逐元素计数比较，同时抓住重复和丢失。上游 vLLM 提交 `13148496` 的 `vllm/v1/core/block_pool.py::get_new_blocks` 同样先检查可用总量。本课每个物理块独占，尾块最多空出 S−1 个位置，代价是尾部碎片与每请求一张索引表。[所有权和失败原子性测试](../../../tests/unit/test_block_pool.py)

## 基线与复现

开工时 `refs/heads/v0.6.0` 和 `refs/heads/main` 均为 `0b80e25bb92c6165748488baa45c690510cf07fb`，实现与 UT 无差异。上一版的 Scheduler 持有 FIFO 和运行槽，Request 持有 ID、输出和缓存，cache_rows 按执行成员临时组行。完整注意力的 K/V 有历史 token 轴，本版将它们交给物理块。Qwen 线性注意力的卷积和递推状态汇总了此前输入，继续随请求保存。分配数量和已写长度分开，模型取数留到后两课。

在[项目虚拟环境](../v0.1.0/02-test-environment.md)使用 `python -m pip install -r requirements.txt`。Windows / Python 3.12.10 开工前实测 37 项通过。下列 CPU 必验命令在本课终点收集 39 项，终点提交见[变更记录](../../../CHANGELOG.md)。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

练习：A 已占一个块后，申请扩到 7 个 token。三个块最多能放 6 个 token，检查失败前后 A 的表和空闲编号顺序。

---

[上一课：11 运行槽复用](../v0.6.0/03-slot-reuse.md) · [教程目录](../README.md) · [下一课：13 块表与跨块读写](02-block-table.md)
