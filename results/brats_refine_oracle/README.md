# BraTS 精修上限实验（2026-12-15）

问题：关系推理模块里的内容（节点注意力、节点属性、存在性门控、边权）能否把"精修"指到对的地方——判断一例有没有 ET、找出错误体素——与上限相比能拿到多少。
设计、结果与结论见 `EXPERIMENTS.md` 5.9；生成脚本 `scripts/brats_refine_oracle.py`。

- 模型：协议 P2 的 R2（`p2_r2_nodes`，区域节点、无门控）与 R3A+D（`p2_r3ad_nested`，存在性门控 + 逐体素嵌套输出），BraTS 2018 五折各自第 80 轮的 `last.ckpt`（训练代码 be80de0），每个模型只在自己的验证折上推理，合计 285 例。不训练。
- 推理：本机 RX 7900 XTX，执行设置与训练相同（depth_sliced、bf16、channels_last_3d），PyTorch 2.11.0+ROCm7.2；570 次前向共 398 s。逐例 Dice 与各 run 自己的验证记录对账，最大差 0.0001（GPU 求和次序），uint8 保存的概率与原始预测阈值化后完全一致。
- 代码：推理与分析运行时脚本尚未提交（`header.json` 中 `dirty: true`）；运行所用脚本与本分支提交的 `scripts/brats_refine_oracle.py` 相同（SHA256 前 16 位 f2eac2bdcdeb7de2）。
- 判别器（第一部分的病例级判断、第二部分的体素级错误图）都在另外四折上拟合，只用于被留出的那一折。

| 文件 | 内容 |
| --- | --- |
| `summary.txt` | 汇总：第一部分各判断规则的 ET Dice、占上限比例、清掉的误报与误清的真 ET；第二部分各错误图在 4 个精修预算下的 Dice、占上限比例、错误体素召回率与配对检验 |
| `summary.json` | 与 `summary.txt` 相同内容的结构化版本 |
| `part1_r2.csv`、`part1_r3ad.csv` | 第一部分逐例：真值有无 ET、不带门控的 ET 预测体素数、保留/清空/模型输出与各规则下的 ET 官方 Dice |
| `header.json` | 推理记录：各折 run、checkpoint SHA256、轮次、训练提交、源码一致性、执行设置 |

逐例概率图、注意力图与节点属性（约 2 GB）不上传，在本机 `outputs/brats_refine_oracle/`。
