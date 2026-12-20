"""Локальные проверки без запросов к модели. python -m unittest -v"""

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openai.types.chat import ChatCompletion

from agent import Journal, Memory, StudyAgent
from app import build_clients, verify_traces
from tools import CATALOG, TOOLS, execute_tool


def response(name=None, arguments=None, *, content="Готово.", reason=None):
    message = {"role": "assistant", "content": content if name is None else None}
    if name:
        message["tool_calls"] = [{"id": "call-test", "type": "function",
                                   "function": {"name": name, "arguments": arguments}}]
    return ChatCompletion.model_validate({
        "id": "test", "created": 0, "object": "chat.completion", "model": "test",
        "choices": [{"index": 0, "finish_reason": reason or ("tool_calls" if name else "stop"),
                     "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.memory = Memory(self.root / "memory.sqlite3")
        self.journal = Journal(self.root / "log.jsonl")
        self.output = redirect_stdout(StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def agent(self, client):
        return StudyAgent(client, "test", self.memory, self.journal, tracer=None)

    def test_all_three_tools_follow_model_choice(self):
        for name in TOOLS:
            with self.subTest(name=name):
                args = {"topic": "lists"}
                if name == "make_study_plan":
                    args["minutes_per_day"] = 25
                client = FakeClient([response(name, json.dumps(args)), response()])
                result = self.agent(client).ask("Произвольный текст без ключевых слов", name)
                self.assertEqual(result["tool_calls"][0]["name"], name)
                self.assertEqual(result["tool_calls"][0]["status"], "ok")
                self.assertEqual(result["usage"]["total"], 30)
                sent = client.requests[1]["messages"]
                self.assertEqual(sent[-1]["role"], "tool")
                self.assertEqual(sent[-1]["tool_call_id"], sent[-2]["tool_calls"][0]["id"])
                self.assertEqual(client.requests[0]["tool_choice"], "auto")

    def test_memory_restored_and_sessions_isolated(self):
        client = FakeClient([response("make_study_plan", '{"topic":"lists","minutes_per_day":25}'), response()])
        self.agent(client).ask("Первый план", "same")
        restored = Memory(self.memory.path)
        next_client = FakeClient([response(), response()])
        new_agent = StudyAgent(next_client, "test", restored, self.journal, tracer=None)
        result = new_agent.ask("Пересчитай", "same")
        self.assertEqual(result["history_messages"], 4)
        self.assertEqual(next_client.requests[0]["messages"][1]["content"], "Первый план")
        self.assertIn("tool", [m["role"] for m in next_client.requests[0]["messages"]])
        fresh = new_agent.ask("Новая беседа", "different")
        self.assertEqual(fresh["history_messages"], 0)
        self.assertEqual(len(next_client.requests[1]["messages"]), 2)

    def test_tool_error_returned_to_model(self):
        for name, args in [("unknown", "{}"), ("get_exercise", "not json"),
                           ("make_study_plan", '{"topic":"lists","minutes_per_day":0}')]:
            with self.subTest(name=name, args=args):
                client = FakeClient([response(name, args), response(content="Уточните запрос.")])
                result = self.agent(client).ask("Запрос", "validation")
                self.assertEqual(result["tool_calls"][0]["status"], "error")
                self.assertIn("error", json.loads(client.requests[1]["messages"][-1]["content"]))

    def test_failed_turn_does_not_damage_history(self):
        self.agent(FakeClient([response()])).ask("Привет", "same")
        before = self.memory.load("same")
        client = FakeClient([response("get_exercise", '{"topic":"dicts"}'), ConnectionError("test")])
        with self.assertRaises(ConnectionError):
            self.agent(client).ask("Упражнение", "same")
        self.assertEqual(self.memory.load("same"), before)
        records = [json.loads(line) for line in self.journal.path.read_text().splitlines()]
        self.assertEqual(records[-1]["event"], "request_failed")

    def test_limits_stop_repeated_tool_calls(self):
        client = FakeClient([response("get_exercise", '{"topic":"loops"}') for _ in range(8)])
        with self.assertRaisesRegex(RuntimeError, "8 шагов"):
            self.agent(client).ask("Упражнение", "loop")
        self.assertEqual(self.memory.load("loop"), [])

    def test_rejects_empty_and_truncated_answers(self):
        for reply in [response(content=""), response(content="Часть", reason="length")]:
            with self.subTest(reply=reply):
                with self.assertRaises(RuntimeError):
                    self.agent(FakeClient([reply])).ask("Вопрос", "empty")
                self.assertEqual(self.memory.load("empty"), [])

    def test_input_validation_before_api_call(self):
        client = FakeClient([])
        for query, session in [(" ", "ok"), ("a" * 2001, "ok"), ("Привет", "../bad")]:
            with self.subTest(session=session):
                with self.assertRaises(ValueError):
                    self.agent(client).ask(query, session)
        self.assertEqual(client.requests, [])

    def test_greeting_finishes_without_tools(self):
        result = self.agent(FakeClient([response(content="Здравствуйте!")])).ask("Привет", "greeting")
        self.assertEqual(result["tool_calls"], [])
        self.assertEqual(result["model_calls"], 1)

    def test_four_calls_in_one_response_keep_individual_ids(self):
        reply = response("get_topic_info", '{"topic":"lists"}')
        call_type = type(reply.choices[0].message.tool_calls[0])
        reply.choices[0].message.tool_calls = [call_type.model_validate({
            "id": "call-" + topic, "type": "function",
            "function": {"name": "get_topic_info", "arguments": json.dumps({"topic": topic})},
        }) for topic in CATALOG]
        client = FakeClient([reply, response()])
        result = self.agent(client).ask("Объясни все четыре темы", "all-topics")
        self.assertEqual(len(result["tool_calls"]), 4)
        sent = client.requests[1]["messages"]
        tool_messages = [message for message in sent if message["role"] == "tool"]
        self.assertEqual({m["tool_call_id"] for m in tool_messages}, {"call-" + t for t in CATALOG})
        self.assertEqual({json.loads(m["content"])["topic"] for m in tool_messages}, set(CATALOG))

    def test_total_tool_limit_stops_before_execution(self):
        reply = response("get_exercise", '{"topic":"lists"}')
        reply.choices[0].message.tool_calls *= 13
        with self.assertRaisesRegex(RuntimeError, "лимит вызовов"):
            self.agent(FakeClient([reply])).ask("Запрос", "too-many")
        events = [json.loads(line)["event"] for line in self.journal.path.read_text().splitlines()]
        self.assertNotIn("tool_selected", events)
        self.assertEqual(self.memory.load("too-many"), [])

    def test_sqlite_connections_are_closed(self):
        original_connect = sqlite3.connect
        connections = []

        def tracked_connect(*args, **kwargs):
            db = original_connect(*args, **kwargs)
            connections.append(db)
            return db

        with patch("agent.sqlite3.connect", side_effect=tracked_connect):
            memory = Memory(self.root / "closure.sqlite3")
            memory.save("test", [{"role": "user", "content": "Привет"}])
            self.assertEqual(len(memory.load("test")), 1)
        self.assertEqual(len(connections), 3)
        for db in connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                db.execute("SELECT 1")

    def test_session_limit_and_normalized_input(self):
        client = FakeClient([response()])
        self.agent(client).ask("  Привет  ", "trim")
        self.assertEqual(client.requests[0]["messages"][-1]["content"], "Привет")
        self.memory.save("full", [{"role": "user", "content": "Привет"}] * 30)
        with self.assertRaisesRegex(ValueError, "30 запросов"):
            self.agent(client).ask("Ещё вопрос", "full")
        self.assertEqual(len(client.requests), 1)


class ToolTests(unittest.TestCase):
    def test_plan_preserves_time_and_daily_limit(self):
        for topic, data in CATALOG.items():
            for budget in range(10, 121):
                with self.subTest(topic=topic, budget=budget):
                    _, plan = execute_tool("make_study_plan", json.dumps({"topic": topic, "minutes_per_day": budget}))
                    total = sum(duration for _, duration in data["steps"])
                    self.assertEqual(plan["total_minutes"], total)
                    self.assertEqual(sum(day["minutes"] for day in plan["days"]), total)
                    self.assertEqual(len(plan["days"]), (total + budget - 1) // budget)
                    actual = {}
                    for day in plan["days"]:
                        self.assertTrue(0 < day["minutes"] <= budget)
                        self.assertEqual(sum(a["minutes"] for a in day["activities"]), day["minutes"])
                        for item in day["activities"]:
                            actual[item["title"]] = actual.get(item["title"], 0) + item["minutes"]
                    self.assertEqual(actual, dict(data["steps"]))

    def test_untrusted_arguments_rejected(self):
        invalid = ["{}", "[]", "null", "{", '{"topic":"not-supported"}',
                   '{"topic":"lists","minutes_per_day":true}',
                   '{"topic":"lists","minutes_per_day":"25"}',
                   '{"topic":"lists","minutes_per_day":25.5}',
                   '{"topic":"lists","minutes_per_day":121}',
                   '{"topic":"lists","minutes_per_day":-1}',
                   '{"topic":"lists","minutes_per_day":25,"extra":"field"}']
        for raw in invalid:
            with self.subTest(raw=raw):
                _, result = execute_tool("make_study_plan", raw)
                self.assertIn("error", result)
        self.assertIn("error", execute_tool("__import__", "{}")[1])


class AppTests(unittest.TestCase):
    def setUp(self):
        env = {name: "test-value" for name in (
            "YANDEX_API_KEY", "YANDEX_FOLDER_ID", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")}
        self.env = patch.dict(os.environ, env, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        dotenv = patch("app.load_dotenv")
        dotenv.start()
        self.addCleanup(dotenv.stop)

    def test_auth_failure_and_connection_error_close_tracer(self):
        for outcome in [False, ConnectionError("test")]:
            with self.subTest(outcome=outcome), patch("app.Langfuse") as constructor:
                tracer = constructor.return_value
                if isinstance(outcome, Exception):
                    tracer.auth_check.side_effect = outcome
                else:
                    tracer.auth_check.return_value = outcome
                with self.assertRaises((RuntimeError, ConnectionError)):
                    build_clients(prompt=False)
                tracer.shutdown.assert_called_once()

    def test_client_creation_error_closes_both_resources(self):
        with patch("app.Langfuse") as lf, patch("app.httpx.Client") as http, \
                patch("app.OpenAI", side_effect=RuntimeError("test")):
            lf.return_value.auth_check.return_value = True
            with self.assertRaises(RuntimeError):
                build_clients(prompt=False)
            lf.return_value.shutdown.assert_called_once()
            http.return_value.close.assert_called_once()

    def test_successful_start_transfers_resource_ownership(self):
        with patch("app.Langfuse") as lf, patch("app.httpx.Client") as http, patch("app.OpenAI") as sdk:
            lf.return_value.auth_check.return_value = True
            client, model, tracer = build_clients(prompt=False)
            self.assertIs(client, sdk.return_value)
            self.assertIs(tracer, lf.return_value)
            self.assertEqual(model, "gpt://test-value/yandexgpt/rc")
            lf.return_value.shutdown.assert_not_called()
            http.return_value.close.assert_not_called()

    def test_trace_verification_waits_for_complete_observations(self):
        tracer = MagicMock()
        observations = self.trace_observations()
        tracer.api.observations.get_many.side_effect = [
            SimpleNamespace(data=observations[:1]),
            SimpleNamespace(data=observations),
        ]
        rows = [{"trace_id": "test-trace", "case_id": "test", "session_id": "test-session",
                 "model_calls": 1, "tool_calls": [{}]}]
        with patch("app.time.sleep"):
            verified = verify_traces(tracer, rows)
        self.assertTrue(verified[0]["verified"])
        self.assertEqual(verified[0]["observations"], 3)
        self.assertEqual(tracer.api.observations.get_many.call_count, 2)

    def test_trace_verification_rejects_missing_tools(self):
        tracer = MagicMock()
        tracer.api.observations.get_many.return_value = SimpleNamespace(
            data=self.trace_observations()[:2])
        rows = [{"trace_id": "test-trace", "case_id": "test", "session_id": "test-session",
                 "model_calls": 1, "tool_calls": [{}]}]
        with patch("app.time.sleep"), self.assertRaisesRegex(RuntimeError, "не подтвердил"):
            verify_traces(tracer, rows)

    @staticmethod
    def trace_observations():
        return [
            SimpleNamespace(type="AGENT", name="study-agent", id="root",
                            parent_observation_id=None, session_id="test-session"),
            SimpleNamespace(type="GENERATION", id="generation", parent_observation_id="root"),
            SimpleNamespace(type="TOOL", id="tool", parent_observation_id="root"),
        ]

    def test_trace_verification_rejects_missing_root(self):
        tracer = MagicMock()
        tracer.api.observations.get_many.return_value = SimpleNamespace(
            data=self.trace_observations()[1:])
        rows = [{"trace_id": "test-trace", "case_id": "test", "session_id": "test-session",
                 "model_calls": 1, "tool_calls": [{}]}]
        with patch("app.time.sleep"), self.assertRaisesRegex(RuntimeError, "не подтвердил"):
            verify_traces(tracer, rows)

    def test_trace_verification_rejects_unrelated_observations(self):
        for index in (1, 2):
            with self.subTest(index=index):
                tracer = MagicMock()
                data = self.trace_observations()
                data[index].parent_observation_id = "other-root"
                tracer.api.observations.get_many.return_value = SimpleNamespace(data=data)
                rows = [{"trace_id": "test-trace", "case_id": "test", "session_id": "test-session",
                         "model_calls": 1, "tool_calls": [{}]}]
                with patch("app.time.sleep"), self.assertRaisesRegex(RuntimeError, "не подтвердил"):
                    verify_traces(tracer, rows)

    def test_trace_verification_rejects_wrong_session(self):
        tracer = MagicMock()
        data = self.trace_observations()
        data[0].session_id = "other-session"
        tracer.api.observations.get_many.return_value = SimpleNamespace(data=data)
        rows = [{"trace_id": "test-trace", "case_id": "test", "session_id": "test-session",
                 "model_calls": 1, "tool_calls": [{}]}]
        with patch("app.time.sleep"), self.assertRaisesRegex(RuntimeError, "не подтвердил"):
            verify_traces(tracer, rows)


if __name__ == "__main__":
    unittest.main()
