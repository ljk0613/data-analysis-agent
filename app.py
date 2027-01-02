import io
import json
import os
import re
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from analysis_engine import execute_analysis, local_plan, numeric_columns, text_columns, tool_profile, verify_result

st.set_page_config(page_title="AI 数据分析助手", page_icon="📊", layout="wide")


SUPPORTED_FILE_TYPES = ["csv", "xlsx", "xls", "json", "parquet"]


TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "aggregate", "description": "按分类字段汇总数值字段", "parameters": {"type": "object", "properties": {"metric": {"type": ["string", "null"]}, "group_by": {"type": ["string", "null"]}}, "required": ["metric", "group_by"]}}},
    {"type": "function", "function": {"name": "trend", "description": "按月分析数值字段趋势", "parameters": {"type": "object", "properties": {"metric": {"type": "string"}, "date_column": {"type": "string"}, "group_by": {"type": ["string", "null"]}}, "required": ["metric", "date_column", "group_by"]}}},
    {"type": "function", "function": {"name": "profile", "description": "检查数据字段、缺失值、重复值和唯一值", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "correlation", "description": "计算数值字段之间的相关性", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "outlier", "description": "使用 IQR 方法检测数值字段异常值", "parameters": {"type": "object", "properties": {"metric": {"type": "string"}}, "required": ["metric"]}}},
]


def _read_csv(raw: bytes) -> pd.DataFrame:
    """Read CSV text saved by Excel, which is often GB18030 rather than UTF-8."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return pd.read_csv(io.BytesIO(raw), encoding="utf-16")
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError("CSV 文件编码无法识别，请另存为 UTF-8 或 GB18030 后重新上传。") from last_error


def _read_data(raw: bytes, filename: str) -> pd.DataFrame:
    """Load a supported tabular file based on its filename extension."""
    suffix = os.path.splitext(filename)[1].lower()
    readers = {
        ".xlsx": pd.read_excel,
        ".xls": pd.read_excel,
        ".json": pd.read_json,
        ".parquet": pd.read_parquet,
    }
    if suffix != ".csv" and suffix not in readers:
        supported = ", ".join(SUPPORTED_FILE_TYPES)
        raise ValueError(f"不支持的文件类型：{suffix or '无扩展名'}。支持：{supported}")
    source = io.BytesIO(raw)
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(source, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    elif suffix == ".csv":
        df = _read_csv(raw)
    else:
        df = readers[suffix](source)
    if "Revenue" not in df.columns and {"Quantity", "Price"}.issubset(df.columns):
        df["Revenue"] = pd.to_numeric(df["Quantity"], errors="coerce") * pd.to_numeric(df["Price"], errors="coerce")
    return df


@st.cache_data(show_spinner=False, max_entries=2)
def load_data_bytes(raw: bytes, filename: str) -> pd.DataFrame:
    """Cache parsed uploads so Streamlit reruns do not re-read large files."""
    return _read_data(raw, filename)


def load_data(uploaded) -> pd.DataFrame:
    raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
    return load_data_bytes(raw, uploaded.name)


def get_setting(name: str) -> str | None:
    """Read deployment secrets first, then fall back to local environment variables."""
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        value = None
    return value or os.getenv(name)


def llm_tool_call(request: str, df: pd.DataFrame) -> Dict[str, Any] | None:
    api_key = get_setting("OPENAI_API_KEY") or get_setting("openai_api_key")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=get_setting("OPENAI_BASE_URL"))
        prompt = (
            f"数据字段: {tool_profile(df)}\n用户需求: {request}\n"
            "请选择一个最适合的工具。必须调用工具，不要直接回答分析结果。"
        )
        messages = [{"role": "system", "content": "你是数据分析 Agent，只能通过工具完成数据分析。"}, {"role": "user", "content": prompt}]
        out = client.chat.completions.create(
            model=get_setting("OPENAI_MODEL") or "gpt-4o-mini",
            messages=messages,
            tools=TOOL_DEFINITIONS,
            tool_choice="required",
            parallel_tool_calls=False,
            temperature=0,
        )
        message = out.choices[0].message
        if not message.tool_calls or len(message.tool_calls) != 1:
            raise ValueError("LLM 必须返回且只能返回一个工具调用。")
        call = message.tool_calls[0]
        arguments = json.loads(call.function.arguments or "{}")
        if not isinstance(arguments, dict):
            raise ValueError("工具参数不是 JSON 对象。")
        arguments["tool"] = call.function.name
        return {"plan": arguments, "client": client, "messages": messages, "assistant_message": message, "tool_call_id": call.id}
    except Exception as exc:
        st.warning(f"LLM 规划失败，已切换本地 Agent：{exc}")
        return None


def llm_final_report(state: Dict[str, Any], result: Dict[str, Any], verification: Dict[str, Any]) -> str | None:
    """Send the verified tool output back through the same Tool Calling conversation."""
    try:
        safe_result = {key: value for key, value in result.items() if key not in {"summary", "category_summary", "correlation_matrix"}}
        if result.get("tool") in {"aggregate", "trend", "profile", "correlation"} and isinstance(result.get("summary"), pd.DataFrame):
            safe_result["summary_preview"] = result["summary"].head(20).to_dict("records")
        followup = list(state["messages"])
        followup.append(state["assistant_message"])
        followup.append({"role": "tool", "tool_call_id": state["tool_call_id"], "content": json.dumps({"result": safe_result, "verification": verification}, ensure_ascii=False, default=str)})
        out = state["client"].chat.completions.create(
            model=get_setting("OPENAI_MODEL") or "gpt-4o-mini",
            messages=followup + [{"role": "user", "content": "请基于已验证的工具结果，用中文给出简洁分析结论；不要重新计算或编造数据。"}],
            temperature=0,
        )
        return out.choices[0].message.content
    except Exception as exc:
        st.warning(f"LLM 报告生成失败，已显示本地报告：{exc}")
        return None


def make_chart(result: Dict[str, Any]):
    summary = result.get("summary")
    if result.get("tool") not in {"aggregate", "trend"} or not isinstance(summary, pd.DataFrame) or len(summary.columns) < 2:
        return None
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if result.get("tool") != "trend":
        summary = summary.head(10)
    if result.get("tool") == "trend":
        ax.plot(summary.iloc[:, 0].astype(str), summary.iloc[:, 1], marker="o", color="#4f46e5")
        ax.set_title(f"{result['metric']} 月度趋势")
    else:
        ax.bar(summary.iloc[:, 0].astype(str), summary.iloc[:, 1], color="#4f46e5")
        ax.set_title(f"{result['metric']} 按 {result['group_by']} 汇总")
    ax.set_ylabel(result["metric"])
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig


def report(result: Dict[str, Any]) -> str:
    if result.get("tool") == "profile":
        quality = result.get("quality", {})
        return (
            f"数据共有 **{result['rows']:,}** 行、**{len(result['summary']):,}** 个字段，"
            f"发现 **{quality.get('duplicate_rows', 0):,}** 行重复记录。"
        )
    if result.get("tool") == "correlation":
        strongest = result["summary"].iloc[0] if not result["summary"].empty else None
        if strongest is None:
            return "没有足够的有效数值对可以计算相关性。"
        return f"共分析 **{len(result['correlation_matrix'])}** 个数值字段，最强相关字段为 **{strongest['column_a']}** 和 **{strongest['column_b']}**，相关系数为 **{strongest['correlation']:.4f}**。"
    if result.get("tool") == "outlier":
        return f"字段 **{result['metric']}** 共发现 **{result['outlier_count']:,}** 个异常值，IQR 判定范围为 **{result['bounds']['lower']:.2f}** 到 **{result['bounds']['upper']:.2f}**。"
    text = f"总计 **{result['total']:,.2f}**，平均值 **{result['mean']:,.2f}**。"
    if result.get("top_item"):
        text += f"按 **{result['group_by']}** 汇总后，最高的是 **{result['top_item']}**，合计 **{result['top_value']:,.2f}**。"
    return text


def run_app() -> None:
    """Render the UI inside one explicit control-flow boundary."""
    st.title("📊 AI Agent 智能数据分析助手")
    st.caption("上传数据文件，用自然语言提问；Agent 会规划工具、执行 Pandas 分析并验证结果。")

    with st.sidebar:
        st.header("实验模式")
        mode = st.radio("选择 Agent 模式", ["LLM + 工具 + 验证", "本地规则 + 工具", "直接统计（基线）"])
        st.info("设置 OPENAI_API_KEY 后可启用真实 Tool Calling；LLM 仅接收字段信息和必要的汇总结果，未设置时自动使用本地规则。")

    request = st.text_area(
        "你想分析什么？",
        "分析销售额变化，找出销售额最高的产品，并绘制图表。",
        help="先输入问题，再上传数据文件；上传后点击分析按钮执行。",
    )
    uploaded = st.file_uploader("上传数据文件", type=SUPPORTED_FILE_TYPES, help="支持 CSV、Excel、JSON 和 Parquet 文件。浏览器完成上传后，页面会显示解析和分析进度。")
    if not uploaded:
        st.markdown("#### 快速开始\n上传包含产品、销售额等字段的 CSV、Excel 或其他支持格式文件。")
        return

    parse_status = st.status("正在接收并解析文件…", expanded=True)
    try:
        parse_status.write("文件已上传，正在读取数据和识别字段。")
        df = load_data(uploaded)
        parse_status.write(f"已读取 {len(df):,} 行、{len(df.columns)} 个字段。")
        parse_status.update(label="文件解析完成", state="complete", expanded=False)
    except Exception as exc:
        parse_status.update(label="文件解析失败", state="error", expanded=True)
        st.error(f"文件读取失败：{exc}")
        return

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("数据预览")
        st.dataframe(df.head(20), width="stretch")
    with right:
        st.metric("记录数", len(df))
        st.write("字段：", ", ".join(df.columns))

    if st.button("▶ 运行分析", type="primary", width="stretch"):
        analysis_progress = st.progress(0, text="准备分析…")
        analysis_status = st.status("正在准备分析…", expanded=True)
        try:
            analysis_progress.progress(10, text="正在准备分析…")
            analysis_status.write("检查数据字段和用户问题。")
            llm_state = None
            if mode == "直接统计（基线）":
                plan = local_plan(df)
                st.caption("基线：不理解自然语言，只执行固定的默认聚合逻辑")
            else:
                if mode.startswith("LLM"):
                    analysis_progress.progress(25, text="正在让 LLM 选择分析工具…")
                    analysis_status.write("等待 LLM 返回 Tool Calling 结果。")
                    llm_state = llm_tool_call(request, df)
                plan = llm_state["plan"] if llm_state else local_plan(df, request)
                with st.expander("Agent 工具规划", expanded=True):
                    st.json(plan)
            analysis_progress.progress(50, text=f"正在执行 {plan['tool']} 工具…")
            analysis_status.write(f"正在执行 `{plan['tool']}`，由 Pandas 完成实际计算。")
            result = execute_analysis(df, plan)
            analysis_progress.progress(75, text="正在验证分析结果…")
            analysis_status.write("检查聚合总和、字段统计和结果一致性。")
            verification = verify_result(df, plan, result)
            if verification["passed"]:
                st.success("工具执行完成，结果校验通过。")
            else:
                st.error("工具执行完成，但结果校验未通过，请检查规划和数据字段。")
            with st.expander("结果验证", expanded=False):
                st.json(verification)
            st.subheader("分析报告")
            analysis_progress.progress(90, text="正在生成分析报告…")
            final_report = llm_final_report(llm_state, result, verification) if llm_state and verification["passed"] else None
            st.markdown(final_report or report(result))
            chart = make_chart(result)
            if chart:
                st.pyplot(chart, width="stretch")
            st.subheader("汇总结果")
            st.dataframe(result["summary"], width="stretch")
            if result.get("category_summary") is not None:
                st.subheader("产品汇总")
                st.dataframe(result["category_summary"], width="stretch")
            if result.get("quality") is not None:
                st.subheader("数据质量详情")
                st.json(result["quality"])
            if result.get("correlation_matrix") is not None:
                st.subheader("相关性矩阵")
                st.dataframe(result["correlation_matrix"], width="stretch")
            invalid_dates = result["summary"].attrs.get("invalid_date_rows", 0)
            if invalid_dates:
                st.warning(f"有 {invalid_dates} 行日期无法解析，已从趋势图中排除。")
            st.download_button("下载汇总 CSV", result["summary"].to_csv(index=False).encode("utf-8-sig"), "analysis_summary.csv", "text/csv")
            if verification["passed"]:
                analysis_progress.progress(100, text="分析完成")
                analysis_status.update(label="分析完成", state="complete", expanded=False)
            else:
                analysis_progress.progress(100, text="验证失败")
                analysis_status.update(label="验证失败：结果需要人工检查", state="error", expanded=True)
                st.warning("当前报告已生成，但结果未通过自动验证，建议检查工具规划和字段选择。")
        except Exception as exc:
            analysis_progress.progress(100, text="分析失败")
            analysis_status.update(label="分析失败", state="error", expanded=True)
            st.error(f"分析失败：{exc}")


if __name__ == "__main__":
    run_app()
