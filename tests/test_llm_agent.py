import json
import unittest
from types import SimpleNamespace

import pandas as pd

from llm_agent import TOOL_DEFINITIONS, final_report, plan_tool_call, safe_result_payload


class FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, name="aggregate", arguments='{"metric": "销售额", "group_by": "产品"}', call_id="call_1"):
        self.function = FakeFunction(name, arguments)
        self.id = call_id


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, *responses):
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


def response(message, total_tokens=None):
    usage = SimpleNamespace(total_tokens=total_tokens) if total_tokens is not None else None
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class LlmAgentTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"日期": ["2026-01-01"], "产品": ["A"], "销售额": [10]})

    def test_plan_tool_call_returns_plan_and_tokens(self):
        client = FakeClient(response(FakeMessage(tool_calls=[FakeToolCall()]), total_tokens=120))

        state = plan_tool_call(client, "test-model", "销售额最高的产品", self.df)

        self.assertEqual(state["plan"], {"metric": "销售额", "group_by": "产品", "tool": "aggregate"})
        self.assertEqual(state["tokens"], 120)
        self.assertEqual(state["tool_call_id"], "call_1")
        call = client.chat.completions.calls[0]
        self.assertEqual(call["model"], "test-model")
        self.assertEqual(call["tools"], TOOL_DEFINITIONS)
        self.assertEqual(call["tool_choice"], "required")
        self.assertEqual(call["temperature"], 0)
        self.assertIn("用户需求: 销售额最高的产品", call["messages"][1]["content"])
        self.assertIn("销售额", call["messages"][1]["content"])

    def test_missing_usage_counts_zero_tokens(self):
        client = FakeClient(response(FakeMessage(tool_calls=[FakeToolCall()])))

        state = plan_tool_call(client, "test-model", "问题", self.df)

        self.assertEqual(state["tokens"], 0)

    def test_plan_tool_call_rejects_missing_or_multiple_tool_calls(self):
        cases = [
            [response(FakeMessage(content="直接回答"))],
            [response(FakeMessage(tool_calls=[FakeToolCall(), FakeToolCall(call_id="call_2")]))],
        ]
        for responses in cases:
            with self.subTest(responses=len(responses)):
                with self.assertRaisesRegex(ValueError, "只能返回一个工具调用"):
                    plan_tool_call(FakeClient(*responses), "test-model", "问题", self.df)

    def test_plan_tool_call_rejects_non_object_arguments(self):
        client = FakeClient(response(FakeMessage(tool_calls=[FakeToolCall(arguments="[1, 2]")])))

        with self.assertRaisesRegex(ValueError, "JSON 对象"):
            plan_tool_call(client, "test-model", "问题", self.df)

    def test_final_report_sends_compact_payload_and_counts_tokens(self):
        plan_response = response(FakeMessage(tool_calls=[FakeToolCall()]), total_tokens=120)
        report_response = response(FakeMessage(content="销售额最高的是 A。"), total_tokens=80)
        client = FakeClient(plan_response, report_response)
        state = plan_tool_call(client, "test-model", "问题", self.df)
        result = {
            "tool": "aggregate",
            "metric": "销售额",
            "group_by": "产品",
            "rows": 1,
            "total": 10.0,
            "summary": pd.DataFrame({"产品": ["A"], "销售额_合计": [10]}),
            "category_summary": pd.DataFrame({"产品": ["A"]}),
        }

        text, tokens = final_report(client, "test-model", state, result, {"passed": True, "checks": []})

        self.assertEqual(text, "销售额最高的是 A。")
        self.assertEqual(tokens, 80)
        followup = client.chat.completions.calls[1]["messages"]
        tool_message = followup[-2]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["tool_call_id"], "call_1")
        payload = json.loads(tool_message["content"])
        self.assertTrue(payload["verification"]["passed"])
        self.assertNotIn("summary", payload["result"])
        self.assertNotIn("category_summary", payload["result"])
        self.assertEqual(payload["result"]["summary_preview"], [{"产品": "A", "销售额_合计": 10}])
        self.assertEqual(client.chat.completions.calls[1]["temperature"], 0)

    def test_safe_result_payload_keeps_small_fields(self):
        result = {"tool": "outlier", "metric": "销售额", "outlier_count": 1, "summary": pd.DataFrame({"销售额": [1, 1000]})}

        payload = safe_result_payload(result)

        self.assertEqual(payload, {"tool": "outlier", "metric": "销售额", "outlier_count": 1})
