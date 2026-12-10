# 模型后端的接口

引擎需要回答“下一步选哪个 ID”，模型负责回答“给定这个前缀，各个候选 ID 的分数是多少”。两者通过后端的三个方法和一个属性连接。下面的形状使用 B=1 表示单个请求，L 表示当前前缀长度，V 表示词表大小。[实现源码](../../../mini_vllm/transformers_backend.py)

| 接口 | 调用时机 | 输入与输出 |
|---|---|---|
| `encode(prompt)` | 请求开始时一次 | 文本 → 一维 input_ids 和等长 attention_mask |
| `forward(input_ids, attention_mask)` | 每生成一个 token 调用一次 | 两个形状为 [1,L] 的输入 → [1,L,V] 的 logits |
| `eos_ids` | 引擎追加 ID 后查询 | 结束符集合，决定本次请求是否提前结束 |
| `decode(new_ids)` | 请求结束时一次 | 新增 ID 列表 → 过滤特殊 token 后的文本 |

## 跟踪一次接口调用

在六词词表例子里，encode 把“山水”变成 `[1,2]`，mask 为 `[1,1]`。Engine 在两者外面各加一层列表，表示一个请求。脚本后端返回形状 [1,2,6] 的分数表。Engine 取出最后一行，选出 ID 3，并在自己的前缀与 mask 末尾分别追加 3 和 1。下一次 forward 收到 `[[1,2,3]]` 与 `[[1,1,1]]`。

真实后端遵循同样的接口。它在模型设备上构造输入张量，调用 `self.model(..., use_cache=False)`，把结果的 `.logits` 交还 Engine。这里返回完整分数表，因而“取哪个位置”和“按什么规则选词”都能在引擎代码中找到。改变贪心规则时查 Engine；改变模型的入参或输出格式时查后端。[请求执行代码](../../../mini_vllm/engine.py)

## 让两个请求共享权重

```python
import os
from mini_vllm import load_model

engine = load_model(os.environ["MODEL_DIR"], device="cuda:0")
first = engine.generate("The first eight prime numbers are", max_new_tokens=1)
second = engine.generate("The first eight prime numbers are", max_new_tokens=8)
```

两次调用共用后端持有的 tokenizer 和模型，各自重新编码 prompt 并建立局部前缀。第二次调用的第一步仍从原 prompt 开始。假后端也能通过 `load_model(None, backend=...)` 接入这段循环，便于读者亲手指定末位置分数。[可手算的例子](01-single-request.md)
