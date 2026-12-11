# 同一个请求，每一步的正确分数是什么？

v0.3.0 已经能从“山水”的末位置分数选出“清”，也会拒绝把两个输入位置错报成一个位置的后端。现在把输入延长为“山水山”，约定生成三步。将来把第二次 forward 从四个位置缩为一个位置时，即使选中的 ID 相同，其他候选的分数也可能已经偏离。本课给原循环增加可选观测，保存一条可逐元素对照的轨迹。[上一版执行边界](../v0.3.0/01-model-execution.md)

## 新增代码模块

这张数据流图从左到右读。上方是原有计算路径，下面的分支是在选词前新增的记录点。

```mermaid
flowchart LR
  A["Engine 构造完整前缀和 mask"] --> B["next_token_logits 调用后端 forward"]
  B --> C["核对形状并取末位置"]
  C --> D["Engine 选词、追加、检查 EOS"]
  C -->|开启 capture_logits| E["新增：复制一行到本请求的 trace"]
```

六词表按 ID 排列为 `?, 山, 水, 清, <eos>, <end>`。脚本让三步的胜者依次为 3、2、1。每次 forward 的形状为 `[1,L,6]`，下表保存其中的 `[0,-1,:]`。第一个位置会偏向 0，因此取错行会在第一步暴露。

| 步 | 实际输入 IDs | 有效位 | 末位置分数 | 累积新增 IDs |
|---|---|---|---|---|
| 1 | 1,2,1 | 1,1,1 | 1,0,0,2,0,0 | 3 |
| 2 | 1,2,1,3 | 1,1,1,1 | 1,0,2,0,0,0 | 3,2 |
| 3 | 1,2,1,3,2 | 1,1,1,1,1 | 1,2,0,0,0,0 | 3,2,1 |

`Engine._generate_ids` 在预算校验后创建 `_Trace`，每次 forward 后执行下面的代码。达到第 3 步时额度用完，停止原因为 `length`。[引擎与轨迹](../../../mini_vllm/engine.py) · [末位置提取](../../../mini_vllm/execution.py)

```python
if capture_logits:
    trace.last_logits.append(scores.tolist())
token = int(scores.argmax().item())
```

## 设计收益与代价

ID 只告诉读者哪个候选胜出。保存六个分数可以查出哪个候选先偏离，长度轨迹则可以查出后端从哪一步开始少读或多读了输入。只复制末行可避免 trace 长期持有整张输出张量。开启诊断后，每步仍要向主机复制 V 个分数，三步就是三行，GPU 运行还会引入同步。公开的 `generate` 默认关闭这项记录。

## 基线复核与复现

起点 `refs/heads/v0.3.0` 和本地 `refs/heads/main` 均为 `9ae7de51958c6fee97f456aac5eb32072c285f73`。两端的 `mini_vllm` 和 `tests` 无差异。本课实现提交为 `3bc76d6`。复核覆盖 Engine、execution、TransformersBackend，以及 GenerateTests、BudgetTests、ExecutionTests、WeightTests。后端编码并构造设备张量，执行函数调用 forward、取末位置，引擎拥有前缀并决定停止。因此诊断开关放在引擎内，加载接口可以继续复用。

在 Linux / Python 3.10.12 的独立环境中，先运行 `python -m pip install -r requirements.txt`。原版完整套件实测 18 项通过。以下是本课终点的 CPU 必验命令，第一条检查上表的三组实际入参和全部 18 个分数，第二条实测 19 项通过，失败与跳过均为零。[环境准备](../v0.1.0/02-test-environment.md) · [RecomputeTests.test_three_full_prefixes](../../../tests/unit/test_recompute.py)

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -p test_recompute.py -v
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests/unit -v
```

把脚本的最后一个 ID 从 1 改成 4，预测哪个断言会改变。第三次输入长度仍是 5，末行最大值移到 EOS，停止原因会从 `length` 变为 `eos`。下一课保留这条重算路径，用它检验缓存。
