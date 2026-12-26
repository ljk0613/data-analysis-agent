"""Deterministic analysis tools used by the Streamlit app and tests."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


METRIC_HINTS = ("销售额", "销售", "revenue", "sales", "amount", "金额")
GROUP_HINTS = ("产品", "product", "商品", "类别", "category", "description")
TOOL_NAMES = {"aggregate", "trend", "profile", "correlation", "outlier"}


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
    request_lower = request.lower()
    if any(keyword in request_lower for keyword in ("概览", "摘要", "数据质量", "缺失", "profile", "summary")):
        return {"tool": "profile", "reason": "根据需求关键词选择数据概览工具"}
    if any(keyword in request_lower for keyword in ("相关", "correlation", "关系")):
        return {"tool": "correlation", "reason": "根据需求关键词选择相关性工具"}
    if any(keyword in request_lower for keyword in ("异常", "离群", "outlier", "anomaly")):
        metric = _pick_column(nums, METRIC_HINTS) or (nums[0] if nums else None)
        return {"tool": "outlier", "metric": metric, "reason": "根据需求关键词选择异常值工具"}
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
    if date_column and any(keyword in request_lower for keyword in ("趋势", "变化", "按月", "trend", "monthly", "change")):
        return {"tool": "trend", "metric": metric, "date_column": date_column, "group_by": group, "reason": "根据需求关键词选择按月趋势工具"}
    return {"tool": "aggregate", "metric": metric, "group_by": group, "reason": "根据字段类型和需求关键词选择聚合工具"}


def validate_plan(df: pd.DataFrame, plan: dict[str, Any]) -> dict[str, Any]:
    """Validate an LLM or local plan before it can access dataframe columns."""
    if not isinstance(plan, dict):
        raise ValueError("工具规划必须是 JSON 对象。")
    tool = plan.get("tool", "aggregate")
    if not isinstance(tool, str) or tool not in TOOL_NAMES:
        raise ValueError(f"工具规划中的 tool 必须是 {', '.join(sorted(TOOL_NAMES))}。")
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
    if tool in {"correlation", "profile"}:
        return {"tool": tool, "metric": metric, "group_by": group, "date_column": None}
    if tool == "outlier" and metric is None:
        raise ValueError("异常值工具必须提供 metric 数值列。")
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
    if safe_plan["tool"] == "profile":
        return profile_summary(df)
    if safe_plan["tool"] == "correlation":
        return correlation_summary(df)
    if safe_plan["tool"] == "outlier":
        return outlier_summary(df, metric)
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
        "tool": "aggregate",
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


def profile_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return a compact data-quality profile that is safe to show in the UI."""
    missing = df.isna().sum().rename("missing").to_frame()
    missing["missing_rate"] = (missing["missing"] / len(df)).round(4)
    missing.index.name = "column"
    profile = missing.reset_index()
    profile["dtype"] = profile["column"].map({column: str(dtype) for column, dtype in df.dtypes.items()})
    profile["unique"] = [df[column].nunique(dropna=True) for column in profile["column"]]
    return {
        "tool": "profile",
        "metric": None,
        "group_by": None,
        "rows": len(df),
        "total": float(len(df)),
        "mean": float(len(df)),
        "summary": profile[["column", "dtype", "missing", "missing_rate", "unique"]],
        "quality": {
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_columns": numeric_columns(df),
            "text_columns": text_columns(df),
        },
    }


def correlation_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate pairwise Pearson correlations for numeric columns."""
    columns = numeric_columns(df)
    if len(columns) < 2:
        raise ValueError("相关性分析至少需要两列数值字段。")
    matrix = df[columns].corr(numeric_only=True).round(4)
    pairs = matrix.where(~pd.DataFrame([[i >= j for j in range(len(columns))] for i in range(len(columns))], index=columns, columns=columns)).stack()
    pairs = pairs.rename("correlation").reset_index().rename(columns={"level_0": "column_a", "level_1": "column_b"})
    pairs["abs_correlation"] = pairs["correlation"].abs()
    pairs = pairs.sort_values("abs_correlation", ascending=False).drop(columns="abs_correlation").reset_index(drop=True)
    return {
        "tool": "correlation",
        "metric": None,
        "group_by": None,
        "rows": len(df),
        "total": float(len(columns)),
        "mean": float(matrix.where(~pd.isna(matrix)).stack().mean()),
        "summary": pairs,
        "correlation_matrix": matrix,
    }


def outlier_summary(df: pd.DataFrame, metric: str) -> dict[str, Any]:
    """Detect Tukey IQR outliers in a numeric column."""
    values = pd.to_numeric(df[metric], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"字段 {metric} 没有可用的数值。")
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df.loc[(df[metric] < lower) | (df[metric] > upper)].copy()
    return {
        "tool": "outlier",
        "metric": metric,
        "group_by": None,
        "rows": len(df),
        "total": float(values.sum()),
        "mean": float(values.mean()),
        "summary": outliers,
        "outlier_count": len(outliers),
        "bounds": {"lower": float(lower), "upper": float(upper)},
    }


def verify_result(df: pd.DataFrame, plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Verify invariants after a tool executes; never trusts an LLM narrative."""
    checks: list[dict[str, Any]] = []
    tool = result.get("tool")
    checks.append({"name": "tool_matches_plan", "passed": tool == plan.get("tool", "aggregate")})
    checks.append({"name": "row_count_preserved", "passed": result.get("rows") == len(df)})
    if tool == "aggregate" and result.get("group_by"):
        summary = result.get("summary")
        metric = result.get("metric")
        total = float(summary.iloc[:, 1].sum()) if isinstance(summary, pd.DataFrame) and len(summary.columns) >= 2 else None
        checks.append({"name": "group_sum_equals_total", "passed": total is not None and math.isclose(total, float(df[metric].sum()), rel_tol=1e-9, abs_tol=1e-6)})
    if tool == "trend":
        summary = result.get("summary")
        metric = result.get("metric")
        dates = pd.to_datetime(df[result.get("date_column")], format="mixed", errors="coerce")
        expected_total = float(df.loc[dates.notna(), metric].sum())
        actual_total = float(summary[metric].sum()) if isinstance(summary, pd.DataFrame) and metric in summary else None
        checks.append({"name": "trend_sum_equals_valid_rows", "passed": actual_total is not None and math.isclose(actual_total, expected_total, rel_tol=1e-9, abs_tol=1e-6)})
    if tool == "profile":
        summary = result.get("summary")
        expected_missing = df.isna().sum().to_dict()
        actual_missing = dict(zip(summary["column"], summary["missing"])) if isinstance(summary, pd.DataFrame) and {"column", "missing"}.issubset(summary.columns) else {}
        checks.append({"name": "profile_missing_counts_match", "passed": actual_missing == expected_missing})
        expected_rates = {column: round(count / len(df), 4) for column, count in expected_missing.items()}
        actual_rates = dict(zip(summary["column"], summary["missing_rate"])) if isinstance(summary, pd.DataFrame) and {"column", "missing_rate"}.issubset(summary.columns) else {}
        checks.append({"name": "profile_missing_rates_match", "passed": all(column in actual_rates and math.isclose(float(actual_rates[column]), rate, rel_tol=1e-9, abs_tol=1e-6) for column, rate in expected_rates.items())})
        expected_unique = {column: int(df[column].nunique(dropna=True)) for column in df.columns}
        actual_unique = dict(zip(summary["column"], summary["unique"])) if isinstance(summary, pd.DataFrame) and {"column", "unique"}.issubset(summary.columns) else {}
        checks.append({"name": "profile_unique_counts_match", "passed": actual_unique == expected_unique})
        checks.append({"name": "profile_duplicate_count_matches", "passed": result.get("quality", {}).get("duplicate_rows") == int(df.duplicated().sum())})
    if tool == "correlation":
        expected_matrix = df[numeric_columns(df)].corr(numeric_only=True).round(4)
        actual_matrix = result.get("correlation_matrix")
        checks.append({"name": "correlation_matrix_matches", "passed": isinstance(actual_matrix, pd.DataFrame) and actual_matrix.equals(expected_matrix)})
    if tool == "outlier":
        metric = result.get("metric")
        values = pd.to_numeric(df[metric], errors="coerce").dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        expected_index = df.index[(df[metric] < lower) | (df[metric] > upper)]
        actual_summary = result.get("summary")
        actual_index = actual_summary.index if isinstance(actual_summary, pd.DataFrame) else pd.Index([])
        checks.append({"name": "outlier_rows_match", "passed": result.get("outlier_count") == len(expected_index) and actual_index.equals(expected_index)})
        actual_bounds = result.get("bounds", {})
        bounds_match = isinstance(actual_bounds, dict) and "lower" in actual_bounds and "upper" in actual_bounds
        if bounds_match:
            bounds_match = math.isclose(float(actual_bounds["lower"]), float(lower), rel_tol=1e-9, abs_tol=1e-6) and math.isclose(float(actual_bounds["upper"]), float(upper), rel_tol=1e-9, abs_tol=1e-6)
        checks.append({"name": "outlier_bounds_match", "passed": bounds_match})
    passed = all(check["passed"] for check in checks)
    return {"passed": passed, "checks": checks}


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
