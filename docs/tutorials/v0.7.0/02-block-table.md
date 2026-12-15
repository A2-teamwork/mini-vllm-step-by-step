# A 的位置 1 和位置 2 分别写到哪里？

[教程目录](../README.md) · v0.7.0 · 第 13 课　|　[源码：PagedKV._spans](../../../mini_vllm/paged_kv.py#L27) · [对应测试](../../../tests/unit/test_paged_kv.py#L9)

[跨块寻址](#按逻辑顺序查物理位置) · [可读边界](#复用旧块时谁定义可读范围) · [运行测试](#复现)

[上一课](01-block-pool.md)中，A 的逻辑块表是 [0,2]，B 占着中间的物理块 1。现在要让 attention 读回 A 的连续历史。把整个物理池从小到大遍历会把 B 的 token 混进 A 的上下文。

## 按逻辑顺序查物理位置

下面的映射图只画一个注意力层。每个格子实际存放该层各 KV head 的向量，表中用一个标量表示整组 K；对应 V 等于 K+100。

| 请求与位置 | 表中下标 | 物理块／偏移 | K／V |
|---|---:|---|---|
| A[0] | 0 | 0／0 | 10／110 |
| A[1] | 0 | 0／1 | 11／111 |
| A[2] | 1 | 2／0 | 12／112 |
| A[3] | 1 | 2／1 | 13／113 |
| B[0], B[1] | 0 | 1／0，1／1 | 50／150，51／151 |

`PagedKV._spans` 用 `divmod(t, S)` 把逻辑位置 t 分解成块下标和块内偏移，`table[logical]` 取得物理块号。一次可能横跨多个块，所以每轮最多消费当前块还剩的空间。下面是读写共用的源码节选。[块表读写](../../../mini_vllm/paged_kv.py)

```python
logical, offset = divmod(start, size)
count = min(end - start, size - offset)
yield table[logical], offset, count
start += count
```

例如读 A 的半开区间 [1,3)，先得到 (0,1,1)，再得到 (2,0,1)，两段拼起来是 [11,12]。上游 `vllm/v1/worker/gpu/block_table.py` 的槽映射内核将块号和偏移合成为 `block_number * block_size + block_offset`。本课张量有独立的物理块轴、head 轴、块内位置轴和 head_dim 轴，等价地用块号和偏移两次索引。对读提交为 `13148496`。

## 复用旧块时谁定义可读范围

本课测试停在 A 长度 4，让 B 先结束。释放前 A [0,2]／4、B [1]／2、空闲 0；归还后空闲 1；C 写入 80 后 C [1]／1、空闲又为 0。原 B 的第二格可能仍有数值，但 C 的有效区间只有 [0,1)。`PagedKV.read` 先检查该请求在该层的已写长度，通过后才查表。释放同时删除长度记录与所有权。

```python
k, v = kv.read("A", 7, 1, 3)
assert k.flatten().tolist() == [11, 12]
assert v.flatten().tolist() == [111, 112]
# C 此时只写入一格，读取 kv.read("C", 7, 0, 2) 触发 IndexError
```

**收益与代价。** A 可以使用非相邻块，B 归还块后无需搬移 A 的数据。每层首次写入时按池容量分配 K/V 张量，之后写入只覆盖新增区间。读接口为原有注意力算子拼出连续张量，读取历史仍会复制数据，临时显存随有效长度增长。

## 复现

起点 `d975c51`。在[项目虚拟环境](../v0.1.0/02-test-environment.md)运行 CPU 必验。Windows / Python 3.12.10 的本课完整回归为 41 项，以下命令单独运行新增 2 项。[测试源码](../../../tests/unit/test_paged_kv.py)

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_paged_kv.py -v
```

两个测试分别核对每个物理格子的数值和跨块读回值，以及同一次三 token 写入的跨块切片、多层长度隔离。练习时可将读取区间从 [1,3) 改为 [2,4)，预测只需访问哪个物理块。

---

[上一课：12 块池与所有权](01-block-pool.md) · [教程目录](../README.md) · [下一课：14 分页执行与容量](03-paged-execution.md)
