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
