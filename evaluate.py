"""Three-mode experiment for the data analysis agent.

Runs the same questions on the same datasets in three modes:

- baseline: fixed default aggregation, ignores the question
- rules: field and keyword rules pick the tool and columns
- llm: LLM Tool Calling plans the tool, Pandas executes it and the result is verified

Reports tool selection accuracy, computation accuracy, task completion rate,
average latency and token usage as a Markdown table. Baseline and rules need
no API key; LLM mode runs with --with-llm and an OpenAI-compatible key.

Definitions: tool selection accuracy counts cases whose planned tool equals
the expected tool; task completion counts cases that executed and passed
verify_result; computation accuracy counts completed cases whose result
matches every expected field (dotted paths such as quality.duplicate_rows
are allowed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from analysis_engine import execute_analysis, local_plan, verify_result
from data_loader import read_data
from llm_agent import final_report, plan_tool_call

ROOT = Path(__file__).parent
MODES = ("baseline", "rules", "llm")
MODE_LABELS = {
    "baseline": "直接统计（基线）",
    "rules": "本地规则 + 工具",
    "llm": "LLM + 工具 + 验证",
}
DEFAULT_MODES = ("baseline", "rules")
DEFAULT_MIN_RULES_TOOL_ACCURACY = 0.9
DEFAULT_MIN_RULES_COMPUTATION_ACCURACY = 0.7
MISSING = object()

LlmPlanner = Callable[[str, pd.DataFrame], dict[str, Any]]
LlmReporter = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], tuple[str | None, int]]


def load_cases(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_datasets(cases: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    datasets: dict[str, pd.DataFrame] = {}
    for case in cases:
        relative = case["dataset"]
        if relative in datasets:
            continue
        path = ROOT / relative
        datasets[relative] = read_data(path.read_bytes(), path.name)
    return datasets


def openai_planner(api_key: str, base_url: str | None, model: str) -> tuple[LlmPlanner, LlmReporter]:
    """Build Tool Calling callables backed by an OpenAI-compatible client."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)

    def plan(question: str, df: pd.DataFrame) -> dict[str, Any]:
        state = plan_tool_call(client, model, question, df)
        return {"plan": state["plan"], "tokens": state["tokens"], "state": state}

    def report(
        state: dict[str, Any], result: dict[str, Any], verification: dict[str, Any]
    ) -> tuple[str | None, int]:
        return final_report(client, model, state, result, verification)

    return plan, report


def _lookup(data: dict[str, Any], path: str) -> Any:
    value: Any = data
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return MISSING
    return value


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if pd.isna(actual) or pd.isna(expected):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-6)
    return actual == expected


def matches_expected(result: dict[str, Any] | None, expected: dict[str, Any]) -> bool:
    """Check expected scalar fields (dotted paths allowed) against a tool result."""
    if result is None:
        return False
    for path, wanted in expected.items():
        actual = _lookup(result, path)
        if actual is MISSING or not _values_equal(actual, wanted):
            return False
    return True


def run_case(
    df: pd.DataFrame,
    case: dict[str, Any],
    mode: str,
    llm_planner: LlmPlanner | None = None,
    llm_reporter: LlmReporter | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    tokens = 0
    plan: dict[str, Any] | None = None
    state: dict[str, Any] | None = None
    error: str | None = None
    completed = False
    tool_ok = False
    accurate = False
    try:
        if mode == "baseline":
            plan = local_plan(df)
        elif mode == "rules":
            plan = local_plan(df, case["question"])
        elif mode == "llm":
            if llm_planner is None:
                raise RuntimeError("LLM 模式需要配置 OPENAI_API_KEY 并使用 --with-llm。")
            planned = llm_planner(case["question"], df)
            plan = planned["plan"]
            tokens = int(planned.get("tokens", 0))
            state = planned.get("state")
        else:
            raise ValueError(f"未知模式：{mode}")
        result = execute_analysis(df, plan)
        verification = verify_result(df, plan, result)
        completed = bool(verification["passed"])
        tool_ok = plan.get("tool") == case["tool"]
        accurate = completed and matches_expected(result, case.get("expected", {}))
        if mode == "llm" and completed and llm_reporter is not None and state is not None:
            try:
                _, report_tokens = llm_reporter(state, result, verification)
                tokens += int(report_tokens)
            except Exception as exc:  # The app falls back to the local report; so does the experiment.
                error = f"报告生成失败，已回退本地报告：{exc}"
    except Exception as exc:
        error = str(exc)
    finally:
        latency_ms = (time.perf_counter() - started) * 1000
    return {
        "dataset": case["dataset"],
        "question": case["question"],
        "mode": mode,
        "planned_tool": plan.get("tool") if isinstance(plan, dict) else None,
        "expected_tool": case["tool"],
        "tool_ok": bool(tool_ok),
        "accurate": bool(accurate),
        "completed": bool(completed),
        "latency_ms": latency_ms,
        "tokens": tokens,
        "error": error,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("没有可汇总的记录。")
    count = len(records)
    return {
        "cases": count,
        "tool_selection_accuracy": sum(record["tool_ok"] for record in records) / count,
        "computation_accuracy": sum(record["accurate"] for record in records) / count,
        "task_completion_rate": sum(record["completed"] for record in records) / count,
        "avg_latency_ms": sum(record["latency_ms"] for record in records) / count,
        "total_tokens": sum(record["tokens"] for record in records),
    }


def run_experiment(
    cases: list[dict[str, Any]],
    datasets: dict[str, pd.DataFrame],
    modes: list[str] | tuple[str, ...] = DEFAULT_MODES,
    llm_planner: LlmPlanner | None = None,
    llm_reporter: LlmReporter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for mode in modes:
        for case in cases:
            records.append(run_case(datasets[case["dataset"]], case, mode, llm_planner, llm_reporter))
    summaries = {mode: summarize([record for record in records if record["mode"] == mode]) for mode in modes}
    return records, summaries


def format_report(summaries: dict[str, dict[str, Any]], records: list[dict[str, Any]]) -> str:
    lines = [
        "## 实验汇总",
        "",
        "| 模式 | 题数 | 工具选择准确率 | 计算准确率 | 任务完成率 | 平均耗时(ms) | Token 消耗 |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, metrics in summaries.items():
        lines.append(
            f"| {MODE_LABELS[mode]} | {metrics['cases']} | {metrics['tool_selection_accuracy']:.2%} | "
            f"{metrics['computation_accuracy']:.2%} | {metrics['task_completion_rate']:.2%} | "
            f"{metrics['avg_latency_ms']:.2f} | {metrics['total_tokens']} |"
        )
    lines += ["", "## 未全对明细", ""]
    failures = [record for record in records if not (record["tool_ok"] and record["accurate"])]
    if not failures:
        lines.append("全部题目工具选择与计算均正确。")
    for record in failures:
        if record["tool_ok"]:
            tool_note = "工具正确"
        else:
            tool_note = f"工具错误（应为 {record['expected_tool']}，实际 {record['planned_tool'] or '无'}）"
        parts = [tool_note, "计算准确" if record["accurate"] else "计算不准确"]
        if record["error"]:
            parts.append(f"错误：{record['error']}")
        lines.append(f"- {MODE_LABELS[record['mode']]}｜{record['question']}：{'；'.join(parts)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对比三种实验模式：工具选择准确率、计算准确率、任务完成率、耗时与 Token 消耗")
    parser.add_argument("--with-llm", action="store_true", help="额外运行 LLM + 工具 + 验证 模式（需要 OPENAI_API_KEY）")
    parser.add_argument("--min-rules-tool-accuracy", type=float, default=DEFAULT_MIN_RULES_TOOL_ACCURACY)
    parser.add_argument("--min-rules-computation-accuracy", type=float, default=DEFAULT_MIN_RULES_COMPUTATION_ACCURACY)
    parser.add_argument("--out", type=Path, help="把 Markdown 报告写入指定文件")
    args = parser.parse_args(argv)

    modes = list(DEFAULT_MODES)
    llm_planner: LlmPlanner | None = None
    llm_reporter: LlmReporter | None = None
    if args.with_llm:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            parser.error("--with-llm 需要环境变量 OPENAI_API_KEY。")
        llm_planner, llm_reporter = openai_planner(
            api_key, os.getenv("OPENAI_BASE_URL"), os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        )
        modes.append("llm")

    cases = load_cases(ROOT / "evaluation" / "questions.json")
    datasets = load_datasets(cases)
    records, summaries = run_experiment(cases, datasets, modes, llm_planner, llm_reporter)
    report = format_report(summaries, records)
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")

    failures = []
    rules = summaries.get("rules")
    if rules is not None:
        if rules["tool_selection_accuracy"] < args.min_rules_tool_accuracy:
            failures.append(
                f"本地规则工具选择准确率 {rules['tool_selection_accuracy']:.2%} < {args.min_rules_tool_accuracy:.2%}"
            )
        if rules["computation_accuracy"] < args.min_rules_computation_accuracy:
            failures.append(
                f"本地规则计算准确率 {rules['computation_accuracy']:.2%} < {args.min_rules_computation_accuracy:.2%}"
            )
    if failures:
        print("评测未达标：" + "；".join(failures))
        return 1
    print("评测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
