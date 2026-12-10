# 第四课 · 在独立环境里验证 Qwen3.6 单卡生成

沿用第三课的模型快照和候选 prompt。从 Linux 测试机的项目根目录创建 Python 3.10 虚拟环境，直接依赖见 [requirements.txt](../../../requirements.txt)。镜像配置写入虚拟环境的 pip.conf，安装临时文件放在项目所在数据盘。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
mkdir -p .pip-tmp
TMPDIR="$PWD/.pip-tmp" python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests/unit -v
```

103 实测通过依赖检查，CPU UT 收集 3、通过 3、失败 0、跳过 0。Transformers 5.3.0 的 AutoConfig 识别出 Qwen3_5MoeConfig。首次试跑在参考生成阶段发现旧参数 `use_model_defaults` 不受此版本支持。对照入口移除了该参数，显式设置单束贪心、关闭缓存，使用 temperature=1、top_p=1、top_k=0。复查进程、利用率与显存后，以空闲 GPU 的 UUID 绑定单卡并重新运行。

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$ALLOCATED_GPU_UUID" python -B -m experiments.compare_single --model-dir "$MODEL_DIR"
```

H20 上只加载一次 Qwen3_5MoeForConditionalGeneration，1026 个 BF16 参数张量和 3 个 FP32 buffer 均在 cuda:0。输入 `The first eight prime numbers are` 编码为 `[760,1118,7810,9944,4947,513]`。短 forward 的 logits 为 BF16，形状为 [1,6,248320]。生成配置使用 EOS 248044、248046 和 pad 248044。参考端试跑八步后，两组正式对照均因达到长度上限停止。

| 上限 | 两端实测新增 IDs | 两端 forward 的前缀与全 1 mask 长度 |
|---|---|---|
| 1 | [220] | 6 |
| 8 | [220,17,11,220,18,11,220,20] | 6、7、8、9、10、11、12、13 |

各阶段 CUDA 峰值单位为字节。

| 阶段 | allocated | reserved |
|---|---:|---:|
| 加载 | 70214746112 | 70269272064 |
| 短 forward | 70268791808 | 70286049280 |
| 候选输入试跑 | 70904138752 | 72752300032 |
| 1 步对照 | 70268795392 | 72752300032 |
| 8 步对照 | 70904138752 | 72752300032 |

复现时可逐行检查第八次调用：实际前缀应为六个输入 ID 加上前七个新增 ID，mask 应有十三个有效位。脚本同时断言两端每一步的完整前缀、mask 与最终新增 IDs。
