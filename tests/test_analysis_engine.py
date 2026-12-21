import pandas as pd
import unittest

from analysis_engine import execute_analysis, local_plan, trend_summary, validate_plan


class AnalysisEngineTests(unittest.TestCase):
    def setUp(self):
        self.sales_df = pd.DataFrame(
            {
                "日期": ["2026-01-01", "2026-02-01", "2026-02-03"],
                "产品": ["A", "B", "A"],
                "销售额": [10, 20, 5],
            }
        )

    def test_local_plan_and_aggregation_find_top_product(self):
        result = execute_analysis(self.sales_df, local_plan(self.sales_df))

        self.assertEqual(result["total"], 35)
        self.assertEqual(result["top_item"], "B")
        self.assertEqual(result["top_value"], 20)

    def test_invalid_llm_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "不存在"):
            validate_plan(self.sales_df, {"metric": "不存在", "group_by": "产品"})

    def test_invalid_plan_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "JSON 对象"):
            validate_plan(self.sales_df, [])
        with self.assertRaisesRegex(ValueError, "必须是字符串"):
            validate_plan(self.sales_df, {"metric": 123, "group_by": "产品"})

    def test_trend_plan_executes_through_analysis_tool(self):
        plan = local_plan(self.sales_df, "分析销售额变化，按月绘制趋势")
        result = execute_analysis(self.sales_df, plan)

        self.assertEqual(result["tool"], "trend")
        self.assertEqual(result["top_item"], "B")
        self.assertEqual(result["summary"].to_dict("records")[1]["销售额"], 25)

    def test_datetime_date_column_is_detected(self):
        frame = self.sales_df.copy()
        frame["日期"] = pd.to_datetime(frame["日期"])

        self.assertEqual(local_plan(frame, "查看销售额趋势")["tool"], "trend")

    def test_invalid_dates_are_counted(self):
        frame = self.sales_df.copy()
        frame.loc[0, "日期"] = "not-a-date"

        result = trend_summary(frame, "销售额", "日期")
        self.assertEqual(result.attrs["invalid_date_rows"], 1)

    def test_empty_dataframe_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "没有数据行"):
            execute_analysis(pd.DataFrame(columns=["产品", "销售额"]), {"metric": "销售额", "group_by": "产品"})

    def test_trend_summary_aggregates_by_month(self):
        trend = trend_summary(self.sales_df, "销售额", "日期")

        self.assertEqual(
            trend.to_dict("records"),
            [
                {"period": "2026-01", "销售额": 10},
                {"period": "2026-02", "销售额": 25},
            ],
        )
