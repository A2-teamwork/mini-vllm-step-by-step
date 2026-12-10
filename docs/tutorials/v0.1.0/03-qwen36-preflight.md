# 从模型快照构造后端

调用 `load_model(model_dir)` 时，模型目录同时提供配置、词表、权重和生成参数。它们各有消费者。以 Qwen3.6-35B-A3B 为例，同一个目录如何变成可执行的后端，可以沿下面四条连接阅读。[模型入口](../../../mini_vllm/__init__.py) · [后端构造函数](../../../mini_vllm/transformers_backend.py)

| 快照内容 | 谁读取 | 最终影响哪个步骤 |
|---|---|---|
| 模型配置 | AutoConfig 解析配置，后端按 architectures[0] 取模型类 | 该快照声明 Qwen3_5MoeForConditionalGeneration，实例决定 forward 的实现 |
| tokenizer 配置与词表 | AutoTokenizer 构造 tokenizer | encode 和 decode 共享同一套文本与 ID 的映射 |
| 权重索引与分片 | 模型类的 from_pretrained 加载权重 | dtype="auto" 按快照加载，传入 device 时用 device_map 放置整个模型 |
| generation_config 的 EOS | 后端读取模型的 generation_config.eos_token_id，缺省时读取 tokenizer 的 EOS | 后端将结束符整理成集合，Engine 可以识别多个终止 ID |

## 配置如何改变一次请求

文本 `The first eight prime numbers are` 在这个词表中编码为 `[760,1118,7810,9944,4947,513]`。第一次 forward 有六个有效位置，输出形状为 [1,6,248320]。最后一维是模型词表，选中的整数 ID 只有交回同一 tokenizer 才有对应的文本含义。换一套词表，即使 prompt 看起来相同，输入 ID 和解码结果也可能改变。

这个快照的生成配置给出两个 EOS：248046 和 248044。若某一步选出其中之一，Engine 会先把该 ID 加入新增序列，再结束循环。解码时传入 skip_special_tokens=True，于是调试轨迹保留停止依据，而面向调用方的文本只显示续写内容。

## 模型和请求各自活多久

后端创建模型后调用 eval()，其 forward 使用 inference_mode()。同一个模型实例可以反复接受前缀。请求的 token 和 mask 由 Engine 在每次调用中单独创建；本版每步重算完整前缀。对长度为 L 的 prompt，第八次 forward 读取 L+7 个位置，包括 prompt 和前七次选出的 ID。[生成引擎的设计依据](05-generation-engine.md)
