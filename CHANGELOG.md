# 迭代记录

## Unreleased

目标版本 `v0.1.0` 的[第一课](docs/tutorials/v0.1.0/01-single-request.md)已完成 CPU 单请求闭环。手写循环从完整前缀的末位置 logits 贪心选词，追加 token 与有效 mask 位，遇 EOS 或达到上限后解码新增 IDs。

- CPU 必验已运行。从根目录执行 `python -B -m unittest discover -s tests/unit -v`，收集 3、通过 3、失败 0、跳过 0。覆盖首末位置选词、首步 EOS、逐步前缀与 mask、8 步上限和返回文本范围。见[测试代码](tests/unit/test_generate.py)。
- [第二课](docs/tutorials/v0.1.0/02-real-model.md)接入单卡离线加载与[同实例对照入口](experiments/compare_single.py)，记录逐步 IDs、mask、首次分歧及阶段显存。完整 CPU UT 再次通过 3、失败 0、跳过 0。
- 103 单卡预检实测：33 个分片的张量共 105.84 GiB，启动前空闲 95.33 GiB。Transformers 4.57.6 的 AutoConfig 也无法识别该架构。原生 tokenizer 已离线编码；目标模型加载、1 步和 8 步 IDs、mask 与显存峰值待测，版本保持 Unreleased。
