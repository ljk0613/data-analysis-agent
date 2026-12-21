# AI Agent 智能数据分析助手

一个可运行的 Streamlit 实验项目：上传 CSV，用自然语言提出分析需求，Agent 选择 Pandas 工具，生成汇总、图表和报告。

## 运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

Windows 用户也可以直接双击 `启动项目.bat`，它会自动选择可用端口、启动服务并打开浏览器。启动窗口需要保持打开。

直接上传 `sample_sales.csv` 即可体验。若要启用 LLM 规划，设置 `OPENAI_API_KEY`；也支持通过 `OPENAI_BASE_URL` 和 `OPENAI_MODEL` 使用兼容接口。

## 三种实验模式

- 直接统计（基线）：模拟“直接让 LLM 回答”，使用固定统计逻辑。
- 本地规则 + 工具：根据字段和关键词生成工具计划，再执行 Pandas。
- LLM + 工具 + 验证：LLM 输出结构化工具计划，程序执行并检查结果。

可进一步记录每次请求的预测结果、人工标准答案、是否完成任务，计算计算准确率与任务完成率。
