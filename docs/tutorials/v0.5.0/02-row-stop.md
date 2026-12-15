# A 遇到 EOS 后，B 的下一步由谁执行？

[教程目录](../README.md) · v0.5.0 · 第 08 课　|　[源码：Engine._generate_batch_ids](../../../mini_vllm/engine.py#L55) · [对应测试](../../../tests/unit/test_batch.py#L78)

[逐行停止](#固定行号分别更新输出) · [行序断言](#两个能发现输出串行的断言) · [复现对照](#复现-cpu-与真实模型对照)

[上一课](01-fixed-batch.md)把“山”和“山山水”放进同一次 forward。两行的首个输出分别为 3、2。本课沿用这组输入和同一个脚本后端，把 3 加入 EOS 集合并申请三步。A 此时只应交付一个原始 ID，B 还应继续读它自己的缓存。基线为 `c226b53`，两课的实现与配套 UT 均在 `f6e2a3d`。

## 固定行号，分别更新输出

引擎为每行创建一份 `_Trace`，缓存句柄则属于整个批次。以下流程图描述每次批量 forward 之后的控制流。请求是否还能写输出，由其自身轨迹决定。

```mermaid
flowchart TD
    F["沿用上一课的批量 forward，每行选一个候选"] --> R{"这一行此前已遇 EOS？"}
    R -->|是| P["保留轨迹，下轮输入占位，mask 加 0"]
    R -->|否| A["把该行选出的 ID 追加到自己的轨迹"]
    A --> E{"新 ID 属于 EOS 集合？"}
    E -->|是| S["记录 eos"] --> P
    E -->|否| N["准备该行的新 token 和位置，mask 加 1"]
    P --> D{"所有行已处理，且仍有活跃行和剩余额度？"}
    N --> D
    D -->|是| F
    D -->|否| O["按原始输入顺序解码各行新增 IDs"]
```

| 生成步 | A 的本步输入 → 累计输出 | B 的本步输入 → 累计输出 |
|---|---|---|
| 1 | 左填充后的“山” → `[3]`，记录 eos | “山山水” → `[2]` |
| 2 | pad，新增 mask 位 0 → `[3]` | `[2]`，位置 3 → `[2,2]` |
| 3 | pad，新增 mask 位 0 → `[3]` | `[2]`，位置 4 → `[2,2,2]`，额度耗尽 |

下面是 `Engine._generate_batch_ids` 处理一行的源码节选。上一课的 logits 已按行选出 `token`，这里先追加再判停，因此触发停止的 EOS 本身恰好记录一次。初始原因是 `length`，最后一轮选到 EOS 也会将原因更新为 `eos`。后端 decode 会跳过特殊 token，验收因此比较原始 IDs。[引擎](../../../mini_vllm/engine.py)

```python
if trace.stop_reason != "eos":
    trace.input_lengths.append(lengths[row] if step == 0 else 1)
    trace.new_ids.append(token)
    if token in self.backend.eos_ids:
        trace.stop_reason = "eos"
live = trace.stop_reason != "eos"
query[row] = [token if live else pad]
positions[row] = [lengths[row] + step if live else 0]
masks[row].append(int(live))
```

**收益与代价。** 首步结束后，批量缓存的第 1 行仍对应 B。引擎可以接着把 B 的新 token 传给这一行，省去重新编号及搬移缓存的工作。留在批内的 A 仍占据张量和缓存行，模型在第 2、3 步都会计算占位行的候选。写回判断让这些候选无法进入 A 的结果。所有行遇到 EOS 时立即退出循环，批次局部的缓存句柄随调用结束释放。

上游 vLLM 提交 `13148496` 中，`vllm/v1/core/sched/scheduler.py::_update_request_with_output` 针对具体 request 调用 `append_output_token_ids`，随后调用 `check_stop` 并截去停止点之后的 token。两者的共同约束是按请求更新输出。本课整批同时到达，固定行号已经能代表请求身份。

## 两个能发现输出串行的断言

下面是 `test_first_eos_and_length_in_both_orders` 的断言节选。测试先逐条运行，再分别按 `[A,B]` 和 `[B,A]` 合批。变量 a、b 由输入列表查得，换序时两个下标也随之交换。[批处理 UT](../../../tests/unit/test_batch.py)

```python
self.assertEqual(traces, singles)
self.assertEqual((traces[a].new_ids, traces[a].stop_reason), ([3], "eos"))
self.assertEqual((traces[b].new_ids, traces[b].stop_reason), ([2, 2, 2], "length"))
```

若首个 EOS 让整个循环退出，B 会缺两个 ID。若继续给 A 追加 pad，A 的长度就会大于 1，即使解码后看起来仍为空串，第一行的原始轨迹也会暴露问题。将 2 也加入 EOS 集合可以验证另一条分支，两行都在第一步结束，模型只执行一次。这对应 `test_all_eos_releases_batch_after_one_forward`。

## 复现 CPU 与真实模型对照

用项目虚拟环境安装 `python -m pip install -r requirements.txt`。从仓库根目录运行以下必验命令。CPU 实测 Windows / Python 3.12.10 和 Linux / Python 3.10.12 均通过全部 30 项，包括上一课的 4 项和本课的 2 项新增测试。失败与跳过均为零。[环境准备](../v0.1.0/02-test-environment.md) · [依赖锁](../../../requirements.txt)

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" \
  python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14 --compare-batch
```

GPU 必验使用单张 H20 和 Qwen3.6-35B-A3B 的同一个 eval 实例，贪心选词、BF16 权重、启用缓存。权重索引和 tokenizer.json 的 SHA-256 前缀分别为 `41b9356101eb` 和 `5f9e4d4901a9`。26 个权重分片共 71,903,776,776 字节，启动时空闲显存为 102,023,102,464 字节。每个额度先独立生成两次，再将同一对编码输入合批。发布断言要求每行、每步 ID 和停止原因精确相等。脚本在首个 ID 分歧处报告行号、步号、有效前缀和双方候选。[对照脚本](../../../experiments/compare_single.py)

| 固定输入 IDs | 1 步新增 ID | 8 步新增 IDs，两条路径相同 |
|---|---|---|
| `[760,1118,7810]` | `[3665]` | `[3665,314,264,8240,513,25,2228,3]` |
| `[760,1118,7810,9944,4947,513]` | `[220]` | `[220,17,11,220,18,11,220,20]` |

实际 prefill 输入为 `[2,6]`，有效长度为 3、6。第二步 query 为 `[[3665],[220]]`，行位置为 3、6，mask 形状增至 `[2,7]`。第八步的有效长度达到 10、13。两行都因长度结束。固定输入与单跑结果共覆盖 18 个待比较 ID，全部相等。提前 EOS 和行序互换由上面的可控 CPU 用例单独验证。

---

[上一课：07 变长输入合批](01-fixed-batch.md) · [教程目录](../README.md) · [下一课：09 请求入队与调度步](../v0.6.0/01-request-state.md)
