# 从预算检查走到一次模型执行

[教程目录](../README.md) · v0.3.0 · 第 03 课　|　[源码：last_position](../../../mini_vllm/execution.py#L6) · [对应测试](../../../tests/unit/test_execution.py#L23)

[输出校验](#在哪里检查后端输出) · [设计取舍](#设计收益与代价) · [运行测试](#基线与复现)

上一课的“山水”编码为 [1,2]。窗口为 4 时，申请两步可以进入循环，申请三步在第一次 forward 前被拒绝。本课追踪同一个合法请求，看看后端交回的分数怎样成为下一个 token。[上一课的预算判断](../v0.2.0/01-request-budget.md)

## 在哪里检查后端输出

这张单步流程图从左到右读。两个版本都调用同一个 backend.forward，新增的执行函数负责批次维度和输出边界。

```mermaid
flowchart LR
  A["Engine 通过预算检查"] --> B["next_token_logits"]
  B -->|完整前缀和 mask| C["backend.forward"]
  C -->|logits| D["执行函数核对形状并取末位置"]
  D -->|词表分数| E["Engine 选词、追加、判断 EOS"]
```

对脚本 [3,4]，第一次输入的 IDs 和 mask 都是 [1,2] 形状的二维数组，分数表形状为 [1,2,6]。执行函数检查批次为 1、位置数等于前缀长度、词表非空，然后交回六个分数。Engine 选出 3。下一步位置数变为 3，选出 4 后停止。两版本的原始新增 IDs 都是 [3,4]，原因都是 eos，调用均为两次。将上限改为 1，结果为 [3]、length、一次调用。

## 新增代码模块 · 一次 forward 的输出检查

把返回值记成三维表 Z[b,t,v]，三个下标分别选请求、输入位置和候选词。对“山水”，目标运算是固定 b=0、t=1，仅在六个候选词之间取最大值。第一行 `[1,0,0,0,0,0]` 和第二行 `[1,0,0,2,0,0]` 分别会选出 0 和 3。如果直接对整张表执行无轴参数的 `argmax()`，按行展平后最大元素的下标是 6+3=9，已经超出六词词表。先切出一行，返回的下标才天然落在合法 ID 范围内。

这里有两个独立的正确性条件。形状检查能发现后端少交一个位置；若后端交回两行却交换了行序，形状仍然正确。脚本后端故意给首末位置设置不同的胜者，用生成的 ID 检查行的含义。读测试时可以分别找到检查形状和检查行为的断言。[形状用例](../../../tests/unit/test_execution.py) · [选词用例](../../../tests/unit/test_generate.py)

v0.2.0 在 `Engine._generate_ids` 中直接读 `logits[0, -1]`。v0.3.0 将调用和切片移到新增的 `mini_vllm/execution.py::next_token_logits`，在两者之间加入形状检查。以下是简化代码。[执行函数](../../../mini_vllm/execution.py)

```python
logits = backend.forward([prefix], [mask])
shape = tuple(logits.shape)
if len(shape) != 3 or shape[:2] != (1, len(prefix)) or shape[2] == 0:
    raise ValueError(f"expected logits [1, {len(prefix)}, vocab>0], got {shape}")
return logits[0, -1]
```

提交 `6772d2b` 在 `mini_vllm/engine.py::Engine._generate_ids` 的生成循环中替换了这两行。下一个操作仍是 `prefix.append(token)`。[Engine 调用处](../../../mini_vllm/engine.py)

```diff
- logits = self.backend.forward([prefix], [mask])
- token = int(logits[0, -1].argmax().item())
+ scores = next_token_logits(self.backend, prefix, mask)
+ token = int(scores.argmax().item())
```

若“山水”的后端只返回一行，旧调用仍能取到 `[0, -1]`。新调用在返回 `scores` 前就发现位置数应为 2，循环因此不会把错误候选追加到前缀。

## 设计收益与代价

上一版直接索引 logits。若后端意外把两位置输出截成 [1,1,6]，末位置索引仍然有效，生成循环可能默默采纳错误位置。本版在产出 token 之前报告期望和实际形状。每步只读取三个维度并切片；选词和请求状态仍由 Engine 管理。[执行函数](../../../mini_vllm/execution.py) · [调用处](../../../mini_vllm/engine.py)

本版采用完整前缀重算、关闭 cache。下一版接入增量执行时，缓存句柄应归属于单个请求，在该请求结束时释放；后端提供创建和更新缓存的模型操作。共享后端可供多次 generate 使用。

对读上游 commit `13148496dec601c2ccecb732ce9cc3c073c3e440` 的 `vllm/v1/worker/gpu/model_runner.py::load_model`：runner 委托 model_loader.load_model 构造模型，并把实例保存在 self.model。教学版沿用后端持有模型的方式，执行函数只使用已有 forward。[上一步的模型后端](../v0.1.0/01-single-request.md#模型后端的接口)

## 基线与复现

开工时工作树干净，refs/heads/V0.3.0 的 reflog 记录从本地 main 创建。refs/heads/V0.2.0 和 refs/heads/main 都为 `16d45d3b6eb5180e4a39304807bf039b3696a58a`，v0.2.0 tag 指向同一提交。两个分支的生产代码和 UT 无差异。读过 Engine、TransformersBackend、load_model、GenerateTests 和 BudgetTests，复跑原有 11 项通过。沿用公开生成入口、后端、预算、EOS、trace 与 mask 断言，本步只从循环提取单步执行并明确分数表契约。

在仓库根目录用 Python 和 NumPy 运行 CPU 必验命令。新增两项分别核对相同输入轨迹、超预算零额外调用，以及四种错误形状。可将后端的输出改为 [1,1,6]，观察错误中指出的实际位置数。[执行接口 UT](../../../tests/unit/test_execution.py)

```bash
python -B -m unittest discover -s tests/unit -p test_execution.py -v
```

Windows / Python 3.12 的实测结果为新增 2 项通过，连同历史回归共 13 项通过。步骤提交 `6772d2b`。

---

[上一课：02 请求预算与停止条件](../v0.2.0/01-request-budget.md) · [教程目录](../README.md) · [下一课：04 加载权重与映射别名](02-weight-mapping.md)
