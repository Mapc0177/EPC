# EPC

EPC 漏洞检测与源码行定位的精简核心实现：UniXcoder + MIL、窗口证据校准、全窗残差行排序。

## 安装

推荐 Python 3.10；神经计算使用 CUDA。

```bash
pip install -e .             # 数值处理与冻结检测校准
pip install -e ".[neural]"  # 模型、分词与神经行排序
python -m unittest discover -s tests
python -m epc --help
```

## 使用

路径均由调用方提供。预训练 UniXcoder、EPC 检查点与数据另行准备，包内不含权重或论文数据。

```bash
epc plan --tokenizer assets/unixcoder --source example.c --output plan.json
epc detect --model assets/calibration.json --input native_records.jsonl --output predictions.jsonl
CUDA_VISIBLE_DEVICES=1 epc rank --weights assets/ranking_weights.npz --input line_features.jsonl --output rankings.jsonl
```

`detect` 每行接收三个同源原生记录，顺序为种子 20261122/23/24；格式见 [接口说明](docs/interfaces.md)。最终阈值在 **logit 空间**按严格 `>` 判定，不是直接对输出概率应用 0.125。

## 核心代码

| 模块 | 内容 |
|---|---|
| `model.py` / `losses.py` | 原 EPC 模型、分类／配对／弱行监督损失 |
| `source.py` / `windows.py` | 原始字节到物理行、508/254 滑窗及行归属 |
| `aggregation.py` | 六维窗口证据与残差聚合头 |
| `evidence.py` / `calibration.py` | 三种子 30 维证据、开发集分组校准与冻结检测 |
| `ranking.py` | 全窗行特征、12→16→1 排序头及训练 |
| `neural.py` | 显式本地路径加载模型／分词器 |

第四轮检测使用三种子 RAW_BASE 派生的 RAW_WINDOW，最多取前15窗及末窗；定位使用 RAW_LINE_20261122，扫描全窗。两条路径分开。原生排序同分按物理行号；学习排序同分保持原生顺序。训练与校准只使用训练／开发数据，测试与人工参考留在独立评测侧。

本包是核心源码导出，省略工作站调度、九法基线、历史回执和监控。数学核心来源与提取对应见 `SOURCE_MAP.json`；便携接口已做合成输入检查，未重新训练或重跑论文成绩。精确复现历史输出还需原检查点、数据登记与批次上下文。

原项目未指定统一软件许可证；本次未代作者新增许可授权。第三方库、预训练模型与数据依各自许可获取。
