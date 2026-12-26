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

- 直接统计（基线）：模拟“直接让 LLM 回答”，使用固定统计逻辑。
- 本地规则 + 工具：根据字段和关键词生成工具计划，再执行 Pandas。
- LLM + 工具 + 验证：LLM 输出结构化工具计划，程序执行并检查结果。

可进一步记录每次请求的预测结果、人工标准答案、是否完成任务，计算计算准确率与任务完成率。
