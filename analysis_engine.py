"""Deterministic analysis tools used by the Streamlit app and tests."""

from __future__ import annotations

from typing import Any

import pandas as pd


METRIC_HINTS = ("销售额", "销售", "revenue", "sales", "amount", "金额")
GROUP_HINTS = ("产品", "product", "商品", "类别", "category", "description")


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def text_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(exclude="number").columns.tolist()


def tool_profile(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "rows": len(df),
    }


def _pick_column(columns: list[str], hints: tuple[str, ...]) -> str | None:
    return next((column for column in columns if any(hint in column.lower() for hint in hints)), None)


def local_plan(df: pd.DataFrame, request: str = "") -> dict[str, Any]:
    nums, texts = numeric_columns(df), text_columns(df)
    metric = _pick_column(nums, METRIC_HINTS) or (nums[0] if nums else None)
    group = _pick_column(texts, GROUP_HINTS) or (texts[0] if texts else None)
    date_column = next(
        (
            column
            for column in df.columns
            if any(hint in column.lower() for hint in ("日期", "date", "time", "时间"))
            or pd.api.types.is_datetime64_any_dtype(df[column])
        ),
        None,
    )
    if date_column and any(keyword in request.lower() for keyword in ("趋势", "变化", "按月", "trend", "monthly", "change")):
        return {"tool": "trend", "metric": metric, "date_column": date_column, "group_by": group, "reason": "根据需求关键词选择按月趋势工具"}
    return {"tool": "aggregate", "metric": metric, "group_by": group, "reason": "根据字段类型和需求关键词选择聚合工具"}


def validate_plan(df: pd.DataFrame, plan: dict[str, Any]) -> dict[str, Any]:
    """Validate an LLM or local plan before it can access dataframe columns."""
    if not isinstance(plan, dict):
        raise ValueError("工具规划必须是 JSON 对象。")
    tool = plan.get("tool", "aggregate")
    if not isinstance(tool, str) or tool not in {"aggregate", "trend"}:
        raise ValueError("工具规划中的 tool 必须是 aggregate 或 trend。")
    metric, group = plan.get("metric"), plan.get("group_by")
    if metric is not None and not isinstance(metric, str):
        raise ValueError("工具规划中的 metric 必须是字符串或 null。")
    if group is not None and not isinstance(group, str):
        raise ValueError("工具规划中的 group_by 必须是字符串或 null。")
    if metric is not None and metric not in df.columns:
        raise ValueError(f"规划中的数值列不存在：{metric}")
    if metric is not None and metric not in numeric_columns(df):
        raise ValueError(f"规划中的指标列不是数值列：{metric}")
    if group is not None and group not in df.columns:
        raise ValueError(f"规划中的分组列不存在：{group}")
    date_column = plan.get("date_column")
    if tool == "trend":
        if not isinstance(date_column, str):
            raise ValueError("趋势工具必须提供 date_column 字符串。")
        if date_column not in df.columns:
            raise ValueError(f"规划中的日期列不存在：{date_column}")
    return {"tool": tool, "metric": metric, "group_by": group, "date_column": date_column}


def execute_analysis(df: pd.DataFrame, plan: dict[str, Any]) -> dict[str, Any]:
    """Execute a validated aggregation plan without evaluating generated code."""
    if df.empty:
        raise ValueError("CSV 没有数据行，无法分析。")
    safe_plan = validate_plan(df, plan)
    metric = safe_plan["metric"]
    group = safe_plan["group_by"]
    if not metric:
        raise ValueError("没有找到可分析的数值列。")

    if safe_plan["tool"] == "trend":
        summary = trend_summary(df, metric, safe_plan["date_column"])
        result = {
            "tool": "trend",
            "metric": metric,
            "group_by": safe_plan["group_by"],
            "date_column": safe_plan["date_column"],
            "rows": len(df),
            "total": float(df[metric].sum()),
            "mean": float(df[metric].mean()),
            "summary": summary,
        }
        if safe_plan["group_by"]:
            category_summary = df.groupby(safe_plan["group_by"], dropna=False)[metric].sum().sort_values(ascending=False).reset_index()
            category_summary.columns = [safe_plan["group_by"], f"{metric}_合计"]
            result["category_summary"] = category_summary
            result["top_item"] = str(category_summary.iloc[0][safe_plan["group_by"]])
            result["top_value"] = float(category_summary.iloc[0][f"{metric}_合计"])
        return result

    result: dict[str, Any] = {
        "metric": metric,
        "group_by": group,
        "rows": len(df),
        "total": float(df[metric].sum()),
        "mean": float(df[metric].mean()),
    }
    if group:
        summary = df.groupby(group, dropna=False)[metric].sum().sort_values(ascending=False).reset_index()
        summary.columns = [group, f"{metric}_合计"]
        result["summary"] = summary
        result["top_item"] = str(summary.iloc[0][group])
        result["top_value"] = float(summary.iloc[0][f"{metric}_合计"])
    else:
        result["summary"] = pd.DataFrame({metric: [result["total"]]})
    return result


def trend_summary(df: pd.DataFrame, metric: str, date_column: str) -> pd.DataFrame:
    """Aggregate a numeric metric by a date-like column for a trend chart."""
    if date_column not in df.columns:
        raise ValueError(f"日期列不存在：{date_column}")
    if metric not in numeric_columns(df):
        raise ValueError(f"趋势指标不是数值列：{metric}")
    dates = pd.to_datetime(df[date_column], format="mixed", errors="coerce")
    invalid_count = int(dates.isna().sum())
    if dates.isna().all():
        raise ValueError(f"无法识别日期列：{date_column}")
    trend = pd.DataFrame({"period": dates, metric: df[metric]}).dropna(subset=["period"])
    trend["period"] = trend["period"].dt.to_period("M").astype(str)
    result = trend.groupby("period", as_index=False)[metric].sum()
    result.attrs["invalid_date_rows"] = invalid_count
    return result
