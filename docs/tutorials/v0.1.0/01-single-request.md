# 第一课 · 从输入字符串到第一个生成 token

起点是只有说明文件的工作树，尚无实现 commit，也没有可调用的生成入口。终点代码与 UT 固定在 `a8bad9e8db8beface036d1420c52039f6b966133`。本课要回答的问题是：给定“山水”，模型每次只给一张分数表，引擎怎样决定下一个字，又怎样知道该停？运行本课的例子可以看到两次 forward，最后得到“清”。

## 手算一次 generate("山水", 8)

测试词表按 ID 从 0 到 5 排列为 `["?", "山", "水", "清", "<eos>", "<end>"]`，最后两个 ID 都可以结束生成。脚本 `[3, 4]` 指定每一步末位置得分最高的词。假后端只在 forward 中构造 logits，选词、追加和停止都由引擎执行。

```text
prompt → encode → 完整前缀 IDs 和 mask → forward → 末位置 logits
                        ↑                            ↓
                        └── 继续时追加有效位 1 ── argmax 并追加 ID
                                                     ↓ EOS 或达到长度上限
                                              decode(新增 IDs) → 文本
```

| 步 | forward 的 input_ids | attention_mask | logits 形状 | 首位置 / 末位置 argmax | 追加后的新增 IDs | 判断 |
|---|---|---|---|---|---|---|
| 1 | `[[1,2]]` | `[[1,1]]` | `(1,2,6)` | 0 / 3 | `[3]` | 继续 |
| 2 | `[[1,2,3]]` | `[[1,1,1]]` | `(1,3,6)` | 0 / 4 | `[3,4]` | EOS |

形状的三轴依次是请求、前缀位置和词表。第一步首行是 `[1,0,0,0,0,0]`，末行是 `[1,0,0,2,0,0]`。取 `logits[0,-1]` 得到长度为 6 的向量，最大值 2 对应 ID 3。第二步将 ID 4 写入结果后立即停止。原始新增 IDs 形状为 `(2,)`，解码时过滤特殊 token，返回“清”。

## 沿代码走一遍

1. [load_model](../../../mini_vllm/__init__.py) 接受模型目录，测试通过 `backend=` 注入词表和脚本。[真实后端适配器](../../../mini_vllm/transformers_backend.py) 从本地快照加载权重和 tokenizer，并提供 forward 接口。
2. [Engine.generate 和 _generate_ids](../../../mini_vllm/engine.py) 编码一次，复制初始 IDs 和 mask。每轮把当前的完整前缀作为一行送入 forward，读取末位置，追加选中的 ID 和一个有效位。局部 trace 保存输入长度、原始新增 IDs 和停止原因。
3. 达到上限时循环自然结束，原因是 `length`。命中 EOS 时原因改为 `eos`，直接退出。公开入口只把 trace 中的新增 IDs 交给 decode。

完整前缀重算让每次调用都能直接检查有效上下文。代价是前面的 token 会重复参与计算。缓存可以减少重复计算，也会引入跨步状态；本课先建立逐步可比的基线。

## 上游如何交付新增 token

本地只读 vLLM 源码 commit 为 `13148496dec601c2ccecb732ce9cc3c073c3e440`。沿一次输出读取，`vllm/entrypoints/common/offline.py::_run_engine` 在请求未完成时调用 `self.llm_engine.step()`，把已完成输出加入结果列表。`vllm/v1/engine/llm_engine.py::LLMEngine.step` 从 engine core 取输出并交给 output processor。`vllm/v1/engine/output_processor.py::process_outputs` 将当步的 `new_token_ids` 交给请求自身的 `req_state.detokenizer.update` 更新解码状态。本课只有一个同步请求，新增 IDs 由这一次调用的 trace 持有，结束时统一解码。上游调度、增量解码和 KV 缓存留给后续课次。

## 动手改变一次停止条件

在仓库根目录运行这个例子。将上限从 8 改为 1，再观察打印出来的调用记录。

```bash
python -B -c "import runpy; from mini_vllm import load_model; b=runpy.run_path('tests/unit/test_generate.py')['ScriptedBackend']([3,4]); print(load_model(None, backend=b).generate('山水',8)); print(b.calls)"
```

两种上限都显示“清”。上限为 1 时，循环在选出 ID 3 后结束；上限为 8 时，下一次 forward 选出 EOS 才结束。直接观察文本会错过这一次调用差异。[对应的脚本后端](../../../tests/unit/test_generate.py)
