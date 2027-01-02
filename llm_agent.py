"""OpenAI-compatible Tool Calling helpers shared by the app and the experiment."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from analysis_engine import tool_profile

TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "aggregate", "description": "按分类字段汇总数值字段", "parameters": {"type": "object", "properties": {"metric": {"type": ["string", "null"]}, "group_by": {"type": ["string", "null"]}}, "required": ["metric", "group_by"]}}},
    {"type": "function", "function": {"name": "trend", "description": "按月分析数值字段趋势", "parameters": {"type": "object", "properties": {"metric": {"type": "string"}, "date_column": {"type": "string"}, "group_by": {"type": ["string", "null"]}}, "required": ["metric", "date_column", "group_by"]}}},
    {"type": "function", "function": {"name": "profile", "description": "检查数据字段、缺失值、重复值和唯一值", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "correlation", "description": "计算数值字段之间的相关性", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "outlier", "description": "使用 IQR 方法检测数值字段异常值", "parameters": {"type": "object", "properties": {"metric": {"type": "string"}}, "required": ["metric"]}}},
]

SYSTEM_PROMPT = "你是数据分析 Agent，只能通过工具完成数据分析。"
FOLLOWUP_PROMPT = "请基于已验证的工具结果，用中文给出简洁分析结论；不要重新计算或编造数据。"


def _total_tokens(response: Any) -> int:
    usage = getattr(response, "usage", None)
    total = getattr(usage, "total_tokens", None)
    return int(total) if isinstance(total, (int, float)) else 0


def plan_tool_call(client: Any, model: str, request: str, df: pd.DataFrame) -> dict[str, Any]:
    """First call: ask the model to choose exactly one analysis tool."""
    prompt = (
        f"数据字段: {tool_profile(df)}\n用户需求: {request}\n"
        "请选择一个最适合的工具。必须调用工具，不要直接回答分析结果。"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    out = client.chat.completions.create(
        model=model,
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
    return {
        "plan": arguments,
        "messages": messages,
        "assistant_message": message,
        "tool_call_id": call.id,
        "tokens": _total_tokens(out),
    }


def safe_result_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Drop large frames from a tool result before sending it back to the model."""
    safe_result = {key: value for key, value in result.items() if key not in {"summary", "category_summary", "correlation_matrix"}}
    if result.get("tool") in {"aggregate", "trend", "profile", "correlation"} and isinstance(result.get("summary"), pd.DataFrame):
        safe_result["summary_preview"] = result["summary"].head(20).to_dict("records")
    return safe_result


def final_report(
    client: Any, model: str, state: dict[str, Any], result: dict[str, Any], verification: dict[str, Any]
) -> tuple[str | None, int]:
    """Second call: turn the verified tool output into a Chinese report."""
    followup = list(state["messages"])
    followup.append(state["assistant_message"])
    followup.append(
        {
            "role": "tool",
            "tool_call_id": state["tool_call_id"],
            "content": json.dumps({"result": safe_result_payload(result), "verification": verification}, ensure_ascii=False, default=str),
        }
    )
    out = client.chat.completions.create(
        model=model,
        messages=followup + [{"role": "user", "content": FOLLOWUP_PROMPT}],
        temperature=0,
    )
    return out.choices[0].message.content, _total_tokens(out)
