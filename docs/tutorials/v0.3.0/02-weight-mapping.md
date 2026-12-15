# 一张 6×4 的输出权重表怎样装入模型

[教程目录](../README.md) · v0.3.0 · 第 04 课　|　[源码：load_weights](../../../mini_vllm/weights.py#L33) · [对应测试](../../../tests/unit/test_weights.py#L35)

[错行的后果](#把一行权重换错会选出什么词) · [键名映射](#从键名到模型参数) · [五种快照](#在-cpu-上检验五种快照) · [单卡复现](#单卡复现入口)

[上一课](01-model-execution.md)已经能检验“山水”两位置输入的 logits 形状。现在只改变模型目录中的一个名字：微型模型需要 `lm_head.weight`，快照将这张表保存为 `output.weight`。两者都是六行四列，每行对应一个候选 token。即使 forward 交出的 logits 形状正确，形状本身也无法说明加载的是哪张表。

## 谁负责映射，谁搬运张量

### 把一行权重换错，会选出什么词？

微型 GPT-2 的输出层将四维隐藏向量 h 投影成六个候选分数。把 h 写成列向量，忽略偏置，这一步就是 z = Wh，其中 W 有六行四列。第 i 个 token 的分数是 W 的第 i 行与 h 的点积。行的顺序因此和 tokenizer 的 ID 直接相关。[PyTorch 线性层的权重布局](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html)

用测试里的数字手算一次。W 按行填入 0 到 23，取一个便于观察的示例向量 h=(1,0,0,0)。六个点积就是 W 的第一列，即 `[0,4,8,12,16,20]`，胜者为 ID 5。若装载时把第 0 行与第 5 行交换，矩阵仍是 6×4，胜者却变成 ID 0。这个例子只演算输出投影，实际隐藏向量由模型产生。

因此别名映射只翻译整张张量的参数名，行列顺序和元素值都要保留。`test_exact_alias_loads_tensor` 逐元素比较全部 24 个值，并单独核对仍按原名加载的词嵌入。它能发现只看形状会漏掉的错装。[权重映射 UT](../../../tests/unit/test_weights.py)

### 从键名到模型参数

这张加载流程图从上向下读。旧版直接从 from_pretrained 得到模型；本版在同一次调用的前后各增加一个检查点。

```mermaid
flowchart TD
  A["load_model 读取架构与 tokenizer"] --> B["若有别名：核对源键和目标唯一性"]
  B --> C["Transformers 读取分片、转换权重并放置张量"]
  C --> D{"加载报告有问题？"}
  D -->|有| E["抛出带参数名的异常"]
  D -->|无| F["返回 eval 模型，供原 forward 使用"]
```

调用者可传 `weight_aliases={"output.weight": "lm_head.weight"}`。左边是快照中的完整键，右边是模型参数名。教学层将精确名称转义并锚定，避免点号被当成通配符。它从 safetensors 索引或单文件头读取键名，检查源键存在，拒绝两个源键写入同一个目标，也拒绝链式重命名。没有显式别名时沿用库的原生加载映射。分片读取、模型专用的权重转换、dtype、设备放置和张量赋值均由库承担。[教学加载器](../../../mini_vllm/weights.py) · [接入模型后端的位置](../../../mini_vllm/transformers_backend.py)

## 新增代码模块 · 一个别名怎样到达加载器

v0.3.0 改写 `load_model` 和 `TransformersBackend.__init__`，将可选的 `weight_aliases` 从公开入口传到新模块 `mini_vllm/weights.py`。注入现成后端时没有快照可供重命名，入口会拒绝非空的别名表。[加载入口](../../../mini_vllm/__init__.py) · [后端构造函数](../../../mini_vllm/transformers_backend.py)

下面按调用顺序展开 `weights.py` 中的两个新函数。以六行四列的输出矩阵为例，两步分别回答“该读哪个名字”和“这张表能否装进模型”。[权重加载源码](../../../mini_vllm/weights.py)

| 新函数 | 对例子执行的操作 | 对应的收益与代价 |
|---|---|---|
| `_exact_renames` | 有显式别名时枚举快照键，检查源键存在、目标唯一、映射无链，再把 `output.weight` 转为精确匹配规则 | 两个键争用 `lm_head.weight` 时可在搬运张量前报错，代价是读取并遍历键名 |
| `load_weights` | 将映射交给 `model_class.from_pretrained`，要求库返回加载报告。任何非空问题项都会触发异常，检查通过才返回 `model.eval()` | 即使名字正确，也能拦下形状为 `[5,4]` 的错误矩阵，代价是库可能已经分配了临时模型 |

提交 `85f2662` 新增 `mini_vllm/weights.py`。在 `_exact_renames` 读出快照键名并检查别名源键存在之后，下面这段源码为每个目标名登记来源。

```python
targets = {}
for name in sorted(names):
    target = aliases.get(name, name)
    if target in targets:
        raise ValueError(f"{targets[target]} and {name} both map to {target}")
    if target != name and target in aliases:
        raise ValueError(f"chained weight aliases are unsupported: {name} -> {target}")
    targets[target] = name
return {f"^{re.escape(name)}$": target for name, target in aliases.items()}
```

假设快照同时有 `output.weight` 和 `lm_head.weight`，原名加载的键也参加这个循环，第二次登记同一目标就会抛错。若快照只有前一个输出层键，生成的匹配式是 `^output\.weight$`，它只匹配这个完整键名。

同一文件的 `load_weights` 接着把规则传入模型库。以下节选从可选设备参数已放入 `options` 的位置开始。

```python
if aliases:
    options["key_mapping"] = _exact_renames(model_dir, aliases)
model, report = model_class.from_pretrained(
    model_dir, config=config, dtype="auto", local_files_only=True,
    # Collect named shape errors; reject the provisional model below.
    output_loading_info=True, ignore_mismatched_sizes=True, **options,
)
problems = [f"{field}: {sorted(items)}" for field, items in report.items() if items]
if problems:
    raise ValueError("checkpoint does not match model: " + "; ".join(problems))
return model.eval()
```

`ignore_mismatched_sizes=True` 让库把尺寸差异写入报告。若同名输出表只有五行，报告中的尺寸问题会进入 `problems`，函数在交付模型前抛错。

## 设计收益与代价

调用方可以用原有的 generate 入口处理命名不同的兼容快照。教学层要求实际模型加载报告为空才交付模型。比如把输出矩阵裁成五行，库会报告目标键、收到的 [5,4] 与需要的 [6,4]。为取得这份结构化报告，加载器允许库临时构造模型，再将报告里的问题转成异常。因而错误形状的快照仍可能消耗部分加载时间与内存；显式别名冲突则在读入权重数据之前就能发现。该策略覆盖库报告的有效参数，模型库对权重绑定与模型特有转换的规则仍然生效。

上游 vLLM commit `13148496dec601c2ccecb732ce9cc3c073c3e440` 的 `vllm/model_executor/models/utils.py::WeightsMapper.apply` 遍历 (name, tensor)，调用 _map_name_with_shard 后交付映射结果，可带分片标记。教学版只开放完整键的一对一别名。像专家矩阵的合并和拆分仍由模型库处理。

## 在 CPU 上检验五种快照

在 Linux / Python 3.10 环境按 `python -m pip install -r requirements.txt` 安装依赖。以下测试在临时目录中生成本地 tokenizer、GPT-2 配置和 safetensors 文件，走公开 load_model 入口，无需下载测试权重。[环境说明](../v0.1.0/02-test-environment.md) · [微型权重 UT](../../../tests/unit/test_weights.py)

| 改变什么 | 检查什么 |
|---|---|
| 把 0 至 23 排成 [6,4]，存为 output.weight | 加载后的 lm_head.weight 逐元素精确相等；词嵌入按原名加载 |
| 删除 transformer.ln_f.bias | missing_keys 中有完整名称 |
| 添加 extra.weight | unexpected_keys 中有完整名称 |
| 只保存 output.weight 的前五行 | mismatched_keys 中有 lm_head.weight 和两组形状 |
| 同时存入 output.weight 和 lm_head.weight | 两个源键争用 lm_head.weight，构造模型前拒绝 |

```bash
python -B -m unittest discover -s tests/unit -p test_weights.py -v
python -B -m unittest discover -s tests/unit -v
```

本课从 `6772d2b` 接续。完整 CPU 实测新增执行接口 2 项、权重 5 项、历史 11 项，共 18 项通过，失败 0、跳过 0。练习：将别名的源键拼错，观察错误是否发生在权重实际搬运前。

## 单卡复现入口

在已分配的空闲单卡上，从仓库根目录运行以下必验命令。Qwen3.6-35B-A3B 使用原生键名，仍须通过同一加载报告检查。环境和示例输入沿用[上一版](../v0.2.0/01-request-budget.md)：权重索引及 tokenizer.json 的 SHA-256 前缀为 `41b9356101eb`、`5f9e4d4901a9`，模型原生精度 BF16，26 个分片约 66.97 GiB，单卡需额外容纳激活和临时缓冲。

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" python -B -m experiments.compare_single --model-dir "$MODEL_DIR" --max-model-len 14
```

预期对普通字符串 `The first eight prime numbers are` 编码一次得到 [760,1118,7810,9944,4947,513]。同一模型实例上，两端关闭缓存并使用贪心单束解码。对照时核对 1 步和 8 步的新增长度与每个 ID，要求完全一致；8 次实际输入长度应为 6 至 13，mask 与前缀逐步对齐。各阶段实测状态见[迭代记录](../../../CHANGELOG.md)。

---

[上一课：03 检查模型输出](01-model-execution.md) · [教程目录](../README.md) · [下一课：05 全前缀重算](../v0.4.0/01-full-prefix.md)
