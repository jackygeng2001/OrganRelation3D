# 腹部位置图实验：AMOS22 CT（2026-12-07 至 12-09）

问题：显式给出邻近器官（肝、胃、脾）的位置，能否改善胰腺、胆囊分割，尤其是失败病例。
设计、结果与结论见 `EXPERIMENTS.md` 第 9 节；生成脚本 `scripts/abdomen_location_prior.py`，配置 `configs/abdomen/location_prior.json`（与本目录 `config.json` 相同）。

- 本机 RX 7900 XTX；训练代码 5a8beb8，评估用 d812d87 之后的脚本重算（只新增锚点质量统计，原有数字不变）。
- 训练：官方训练集 200 例；测试：官方验证集 100 例，只作测试。
- 四组：G1 只用 CT，G1b 换种子，G2 加锚点模型预测的位置图，G3 加真实位置图（只作上限）。
- 失败：漏分、预测与真值不重叠、Dice < 0.5、无胆囊病例的误报。

| 文件 | 内容 |
| --- | --- |
| `summary.txt` | 汇总：各组 Dice、失败分类、与 G1 的配对检验和救回例数、预测位置图质量 |
| `cases.csv` | 每个测试病例 × 组 × 器官一行：状态、Dice、真值/预测体素数、最大预测块质心误差（mm） |
| `comparisons.json` | 与 `summary.txt` 相同内容的结构化版本，含救回与新增失败的病例号 |
| `anchor_quality.csv` | 每个训练/测试病例一行：预测肝/胃/脾的 Dice，真实胰腺/胆囊落在预测邻近器官内的比例 |
| `anchor_folds.json` | 锚点模型五折划分 |
| `config.json` | 本次运行的配置 |

模型权重 `final.pt` 的 SHA256 前 16 位：anchor_fold0–4 为 66a9b8179aa797ac、fbce081ad2d16706、a637f45c3a5a8582、1274c00c9175d63d、e027432dcc5c7c5a；anchor_full 108f82658fda54c7；G1 9575a163a4e59a56；G1b f2fa6c79b80a1d41；G2 eab040907f992be0；G3 bb1b7a7fb1ee03b9。
预处理数据、权重与逐例概率图不上传，在本机 `outputs/abdomen_location_prior/`。
