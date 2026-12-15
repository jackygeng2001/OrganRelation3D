# 腹部关系推理四组：AMOS22 CT（2026-12-09 至 12-11）

问题：关系推理方法（含每轮更新轮廓）整套用到腹部器官上，能否改善分割，尤其是胆囊、胰腺这类小而难、贴着别的器官的器官。
设计、结果与结论见 `EXPERIMENTS.md` 第 10 节；生成脚本 `scripts/abdomen_relation.py`，配置 `configs/abdomen/relation_arms.json`（与本目录 `config.json` 相同）。

- 本机 RX 7900 XTX；训练、预测与评估代码 eafdeaa（干净工作区），PyTorch 2.11.0+ROCm7.2。
- 训练：官方训练集 200 例；测试：官方验证集 100 例，只作测试；2×2×4 mm，整例输入。
- 四组：unet（普通 U-Net）、no_relation（骨架 + 节点 + 存在性门控，不传消息）、fixed（固定轮廓上传消息 10 轮）、contour（每轮把节点变回轮廓、重新池化后再传消息）。每组 80 轮取末轮，各跑一次。
- 失败：漏分、预测与真值不重叠、Dice < 0.5、器官不存在时的误报。

| 文件 | 内容 |
| --- | --- |
| `summary.txt` | 汇总：各组 Dice 与失败数、相邻组配对检验与救回例数、边权与"边权置 0"、contour 逐轮轮廓 Dice、无胆囊病例的误报与存在概率 |
| `cases.csv` | 每个测试病例 × 组 × 器官一行：状态、Dice、真值/预测体素数、最大预测块质心误差（mm） |
| `comparisons.json` | 与 `summary.txt` 相同内容的结构化版本，含救回与新增失败的病例号 |
| `config.json` | 本次运行的配置 |

模型权重 `final.pt` 的 SHA256 前 16 位：unet b7886d76ea16f1fe、no_relation 0e696dc4ef0329e0、fixed 7a5fbb6c0b6a62f3、contour db180c2a8d5c74dd。
预处理数据、权重与逐例概率图不上传，在本机 `outputs/abdomen_relation/`。
