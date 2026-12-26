import io
import json
import os
import re
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from analysis_engine import execute_analysis, local_plan, numeric_columns, text_columns, tool_profile

st.set_page_config(page_title="AI 数据分析助手", page_icon="📊", layout="wide")


SUPPORTED_FILE_TYPES = ["csv", "xlsx", "xls", "json", "parquet"]


def _read_data(raw: bytes, filename: str) -> pd.DataFrame:
    """Load a supported tabular file based on its filename extension."""
    suffix = os.path.splitext(filename)[1].lower()
    readers = {
        ".csv": pd.read_csv,
        ".xlsx": pd.read_excel,
        ".xls": pd.read_excel,
        ".json": pd.read_json,
        ".parquet": pd.read_parquet,
    }
    reader = readers.get(suffix)
    if reader is None:
        supported = ", ".join(SUPPORTED_FILE_TYPES)
        raise ValueError(f"不支持的文件类型：{suffix or '无扩展名'}。支持：{supported}")
    source = io.BytesIO(raw)
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(source, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = reader(source)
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


def llm_plan(request: str, df: pd.DataFrame) -> Dict[str, Any] | None:
    api_key = get_setting("OPENAI_API_KEY") or get_setting("openai_api_key")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=get_setting("OPENAI_BASE_URL"))
        prompt = (
            f"数据字段: {tool_profile(df)}\n用户需求: {request}\n"
            "只返回 JSON。普通分类汇总使用 "
            "{\"tool\":\"aggregate\",\"metric\":列名或null,\"group_by\":列名或null}；"
            "用户要求趋势、变化或按月分析时使用 "
            "{\"tool\":\"trend\",\"metric\":列名或null,\"date_column\":日期列名,\"group_by\":产品列名或null}。"
        )
        out = client.chat.completions.create(model=get_setting("OPENAI_MODEL") or "gpt-4o-mini", messages=[{"role": "user", "content": prompt}], temperature=0)
        return json.loads(out.choices[0].message.content)
    except Exception as exc:
        st.warning(f"LLM 规划失败，已切换本地 Agent：{exc}")
        return None


def make_chart(result: Dict[str, Any]):
    summary = result.get("summary")
    if not isinstance(summary, pd.DataFrame) or len(summary.columns) < 2:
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
        st.info("设置 OPENAI_API_KEY 后可启用真实 LLM 规划；未设置时自动使用本地规则。")

    request = st.text_area(
        "你想分析什么？",
        "分析销售额变化，找出销售额最高的产品，并绘制图表。",
        help="先输入问题，再上传数据文件；上传后点击分析按钮执行。",
    )
    uploaded = st.file_uploader("上传数据文件", type=SUPPORTED_FILE_TYPES, help="支持 CSV、Excel、JSON 和 Parquet 文件。")
    if not uploaded:
        st.markdown("#### 快速开始\n上传包含产品、销售额等字段的 CSV、Excel 或其他支持格式文件。")
        return

    try:
        df = load_data(uploaded)
    except Exception as exc:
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
        try:
            if mode == "直接统计（基线）":
                plan = local_plan(df, request)
                result = execute_analysis(df, plan)
                st.caption("基线：直接使用默认统计逻辑")
            else:
                plan = llm_plan(request, df) if mode.startswith("LLM") else None
                plan = plan or local_plan(df, request)
                with st.expander("Agent 工具规划", expanded=True):
                    st.json(plan)
                result = execute_analysis(df, plan)
                if mode.startswith("LLM"):
                    st.success("工具执行完成，结果校验通过。")
            st.subheader("分析报告")
            st.markdown(report(result))
            chart = make_chart(result)
            if chart:
                st.pyplot(chart, width="stretch")
            st.subheader("汇总结果")
            st.dataframe(result["summary"], width="stretch")
            if result.get("category_summary") is not None:
                st.subheader("产品汇总")
                st.dataframe(result["category_summary"], width="stretch")
            invalid_dates = result["summary"].attrs.get("invalid_date_rows", 0)
            if invalid_dates:
                st.warning(f"有 {invalid_dates} 行日期无法解析，已从趋势图中排除。")
            st.download_button("下载汇总 CSV", result["summary"].to_csv(index=False).encode("utf-8-sig"), "analysis_summary.csv", "text/csv")
        except Exception as exc:
            st.error(f"分析失败：{exc}")


if __name__ == "__main__":
    run_app()
