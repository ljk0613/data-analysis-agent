# AI Agent 智能数据分析助手

一个基于 Streamlit 的自然语言数据分析助手。用户上传数据文件后，可以用自然语言提出分析需求，Agent 会选择分析工具，执行 Pandas 处理，生成报告和图表。

支持文件格式：

- CSV
- XLSX
- XLS
- JSON
- Parquet

Excel 文件会自动合并多个工作表；如果存在 `Quantity` 和 `Price` 字段，会自动生成：

```text
Revenue = Quantity × Price
```

中文表头同样适用：存在 `数量` 和 `单价` 且没有 `销售额` 字段时，会自动生成 `销售额 = 数量 × 单价`；无法解析的数值按缺失处理，已存在的收入列不会被覆盖。

直接上传 `sample_sales.csv` 即可体验。若要启用 LLM 规划，设置 `OPENAI_API_KEY`；也支持通过 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` 使用兼容接口。

## 云端部署

本项目支持部署到 Streamlit Community Cloud，不需要用户电脑保持运行：

1. 将仓库推送到 GitHub。
2. 打开 [share.streamlit.io](https://share.streamlit.io/) 并使用 GitHub 登录。
3. 点击 `Create app`，选择仓库 `ljk0613/data-analysis-agent`、分支 `main`、入口文件 `app.py`。
4. 展开 `Advanced settings`，在 `Secrets` 中粘贴 `.streamlit/secrets.toml.example` 的真实配置，并替换 API Key。
5. 点击部署，等待构建完成后使用 Streamlit Cloud 提供的公网 URL。部署完成后，可以在应用的 `Settings` → `Secrets` 中修改配置。

应用会优先读取 Streamlit Cloud Secrets；本地运行时也支持环境变量。真实 API Key 不要写入代码、README 或提交到 GitHub。

## 三种实验模式

- 直接统计（基线）：不理解自然语言，只执行固定的默认聚合逻辑。
- 本地规则 + 工具：根据字段和关键词选择聚合、趋势、概览、相关性或异常值工具，再执行 Pandas。
- LLM + 工具 + 验证：LLM 输出结构化工具计划，程序执行 Pandas 工具，并校验行数、聚合总和、日期有效行、缺失率、唯一值、相关性矩阵和异常值边界。

三种模式可以在同一个数据文件和问题下进行对比，记录工具选择准确率、计算准确率、任务完成率、响应时间和 Token 消耗，形成可复现的实验报告。

### 复现实验

`evaluation/questions.json` 有 12 道题，覆盖 `sample_sales.csv` 与 `evaluation/datasets/orders.csv`（含缺失值、重复行和异常值），每题指定数据集、预期工具和预期结果字段。运行：

```bash
python evaluate.py                             # 基线与本地规则，不需要 API Key
python evaluate.py --with-llm                  # 追加「LLM + 工具 + 验证」模式
python evaluate.py --out evaluation/report.md  # 同时写入 Markdown 报告
```

脚本按模式汇总：

- 工具选择准确率：计划工具等于预期工具的题目占比；
- 计算准确率：任务完成且结果中每个预期字段（支持 `quality.duplicate_rows` 这样的路径）都匹配的题目占比；
- 任务完成率：执行无异常且通过 `verify_result` 的题目占比；
- 平均耗时：每题墙钟耗时（毫秒）；
- Token 消耗：LLM 规划与报告两次调用的合计，基线和本地规则恒为 0。

当前基线（12 题）：

| 模式 | 工具选择准确率 | 计算准确率 | 任务完成率 |
|---|---|---|---|
| 直接统计（基线） | 33.33% | 33.33% | 100.00% |
| 本地规则 + 工具 | 91.67% | 75.00% | 100.00% |

本地规则的三道失分题正好暴露了关键词规则的边界：问「多少件」时仍选择销售额列（指标错误）、「联系」没有命中相关性关键词、「不同渠道」没有命中分组提示。LLM 模式的数字取决于所用模型，配置 `OPENAI_API_KEY`（以及可选的 `OPENAI_BASE_URL`、`OPENAI_MODEL`）后用 `--with-llm` 自行运行对比。

`evaluate.py` 以本地规则的工具选择准确率 ≥ 90%、计算准确率 ≥ 70% 作为回归门槛，低于阈值时以非零状态退出；可用 `--min-rules-tool-accuracy`、`--min-rules-computation-accuracy` 调整。CI 中已执行该脚本。
