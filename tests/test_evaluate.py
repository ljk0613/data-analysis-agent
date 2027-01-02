import io
import unittest
from contextlib import redirect_stdout

import pandas as pd

from evaluate import (
    DEFAULT_MIN_RULES_COMPUTATION_ACCURACY,
    DEFAULT_MIN_RULES_TOOL_ACCURACY,
    ROOT,
    format_report,
    load_cases,
    load_datasets,
    main,
    matches_expected,
    run_case,
    run_experiment,
    summarize,
)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"产品": ["A", "B", "A"], "销售额": [10, 20, 5], "数量": [1, 2, 3]})
        self.case = {
            "dataset": "inline",
            "question": "按产品汇总销售额",
            "tool": "aggregate",
            "expected": {"top_item": "B", "top_value": 20, "total": 35},
        }

    def test_matches_expected_uses_dotted_paths_and_tolerance(self):
        result = {"top_value": 58500.0000001, "quality": {"duplicate_rows": 1}, "rows": 9}

        self.assertTrue(matches_expected(result, {"top_value": 58500, "quality.duplicate_rows": 1}))
        self.assertFalse(matches_expected(result, {"rows": 10}))
        self.assertFalse(matches_expected(result, {"quality.missing_rows": 0}))
        self.assertFalse(matches_expected(None, {"rows": 9}))

    def test_matches_expected_does_not_treat_booleans_as_numbers(self):
        self.assertFalse(matches_expected({"flag": True}, {"flag": 1}))
        self.assertTrue(matches_expected({"flag": True}, {"flag": True}))
        self.assertFalse(matches_expected({"value": float("nan")}, {"value": 0}))

    def test_rules_mode_passes_expected_case_without_tokens(self):
        record = run_case(self.df, self.case, "rules")

        self.assertTrue(record["tool_ok"])
        self.assertTrue(record["accurate"])
        self.assertTrue(record["completed"])
        self.assertEqual(record["tokens"], 0)
        self.assertIsNone(record["error"])

    def test_baseline_ignores_question_and_marks_wrong_tool(self):
        case = {"dataset": "inline", "question": "销售额有异常值吗？", "tool": "outlier", "expected": {"outlier_count": 0}}

        record = run_case(self.df, case, "baseline")

        self.assertFalse(record["tool_ok"])
        self.assertEqual(record["planned_tool"], "aggregate")
        self.assertFalse(record["accurate"])
        self.assertTrue(record["completed"])

    def test_rules_right_tool_but_wrong_metric_is_not_accurate(self):
        case = {
            "dataset": "inline",
            "question": "每个产品卖了多少件？",
            "tool": "aggregate",
            "expected": {"metric": "数量", "top_item": "A", "top_value": 4},
        }

        record = run_case(self.df, case, "rules")

        self.assertTrue(record["tool_ok"])
        self.assertFalse(record["accurate"])

    def test_llm_mode_uses_planner_and_reporter_tokens(self):
        calls = {}

        def planner(question, df):
            calls["question"] = question
            return {
                "plan": {"tool": "aggregate", "metric": "销售额", "group_by": "产品"},
                "tokens": 100,
                "state": {"conversation": True},
            }

        def reporter(state, result, verification):
            calls["reported"] = (state["conversation"], verification["passed"])
            return "报告", 40

        record = run_case(self.df, self.case, "llm", planner, reporter)

        self.assertTrue(record["tool_ok"])
        self.assertTrue(record["accurate"])
        self.assertTrue(record["completed"])
        self.assertEqual(record["tokens"], 140)
        self.assertEqual(calls["question"], "按产品汇总销售额")
        self.assertEqual(calls["reported"], (True, True))

    def test_llm_reporter_failure_keeps_completion_and_plan_tokens(self):
        def planner(question, df):
            return {"plan": {"tool": "aggregate", "metric": "销售额", "group_by": "产品"}, "tokens": 100, "state": {}}

        def reporter(state, result, verification):
            raise RuntimeError("网络中断")

        record = run_case(self.df, self.case, "llm", planner, reporter)

        self.assertTrue(record["completed"])
        self.assertTrue(record["accurate"])
        self.assertEqual(record["tokens"], 100)
        self.assertIn("报告生成失败", record["error"])

    def test_llm_planner_failure_is_recorded(self):
        def planner(question, df):
            raise ValueError("模型返回格式错误")

        record = run_case(self.df, self.case, "llm", planner)

        self.assertFalse(record["completed"])
        self.assertFalse(record["accurate"])
        self.assertEqual(record["error"], "模型返回格式错误")

    def test_llm_mode_without_planner_is_recorded_as_error(self):
        record = run_case(self.df, self.case, "llm")

        self.assertFalse(record["completed"])
        self.assertIn("OPENAI_API_KEY", record["error"])

    def test_summarize_computes_five_metrics(self):
        records = [
            {"tool_ok": True, "accurate": True, "completed": True, "latency_ms": 10.0, "tokens": 5},
            {"tool_ok": False, "accurate": False, "completed": True, "latency_ms": 30.0, "tokens": 0},
        ]

        metrics = summarize(records)

        self.assertEqual(
            metrics,
            {
                "cases": 2,
                "tool_selection_accuracy": 0.5,
                "computation_accuracy": 0.5,
                "task_completion_rate": 1.0,
                "avg_latency_ms": 20.0,
                "total_tokens": 5,
            },
        )

    def test_run_experiment_reports_each_mode(self):
        cases = [
            {"dataset": "inline", "question": "按产品汇总销售额", "tool": "aggregate", "expected": {"top_item": "B"}},
            {"dataset": "inline", "question": "每个产品卖了多少件？", "tool": "aggregate", "expected": {"metric": "数量"}},
        ]

        records, summaries = run_experiment(cases, {"inline": self.df}, ("baseline", "rules"))

        self.assertEqual(len(records), 4)
        self.assertEqual(summaries["rules"]["cases"], 2)
        self.assertEqual(summaries["rules"]["tool_selection_accuracy"], 1.0)
        self.assertEqual(summaries["rules"]["computation_accuracy"], 0.5)
        self.assertEqual(summaries["baseline"]["computation_accuracy"], 0.5)
        self.assertEqual(summaries["rules"]["total_tokens"], 0)

    def test_format_report_lists_metrics_and_failures(self):
        records = [
            {
                "mode": "rules",
                "question": "每个产品卖了多少件？",
                "tool_ok": True,
                "accurate": False,
                "expected_tool": "aggregate",
                "planned_tool": "aggregate",
                "error": None,
            },
            {
                "mode": "rules",
                "question": "按产品汇总销售额",
                "tool_ok": True,
                "accurate": True,
                "expected_tool": "aggregate",
                "planned_tool": "aggregate",
                "error": None,
            },
        ]
        summaries = {
            "rules": {
                "cases": 2,
                "tool_selection_accuracy": 1.0,
                "computation_accuracy": 0.5,
                "task_completion_rate": 1.0,
                "avg_latency_ms": 2.5,
                "total_tokens": 0,
            }
        }

        report = format_report(summaries, records)

        self.assertIn("| 本地规则 + 工具 | 2 | 100.00% | 50.00% | 100.00% | 2.50 | 0 |", report)
        self.assertIn("- 本地规则 + 工具｜每个产品卖了多少件？：工具正确；计算不准确", report)
        self.assertNotIn("按产品汇总销售额：", report)

    def test_format_report_marks_tool_mismatch(self):
        records = [
            {
                "mode": "baseline",
                "question": "销售额有异常值吗？",
                "tool_ok": False,
                "accurate": False,
                "expected_tool": "outlier",
                "planned_tool": "aggregate",
                "error": None,
            }
        ]
        summaries = {
            "baseline": {
                "cases": 1,
                "tool_selection_accuracy": 0.0,
                "computation_accuracy": 0.0,
                "task_completion_rate": 1.0,
                "avg_latency_ms": 1.0,
                "total_tokens": 0,
            }
        }

        report = format_report(summaries, records)

        self.assertIn("工具错误（应为 outlier，实际 aggregate）", report)


class ShippedExperimentTests(unittest.TestCase):
    def test_shipped_cases_meet_rules_thresholds(self):
        cases = load_cases(ROOT / "evaluation" / "questions.json")
        datasets = load_datasets(cases)

        _, summaries = run_experiment(cases, datasets, ("baseline", "rules"))

        rules = summaries["rules"]
        self.assertGreaterEqual(len(cases), 10)
        self.assertEqual({case["dataset"] for case in cases}, set(datasets))
        self.assertGreaterEqual(rules["tool_selection_accuracy"], DEFAULT_MIN_RULES_TOOL_ACCURACY)
        self.assertGreaterEqual(rules["computation_accuracy"], DEFAULT_MIN_RULES_COMPUTATION_ACCURACY)
        self.assertEqual(rules["task_completion_rate"], 1.0)

    def test_main_exits_non_zero_when_thresholds_are_not_met(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            ok_code = main([])
            failed_code = main(["--min-rules-computation-accuracy", "0.99"])

        self.assertEqual(ok_code, 0)
        self.assertEqual(failed_code, 1)
        self.assertIn("评测未达标", buffer.getvalue())
