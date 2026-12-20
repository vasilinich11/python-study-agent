"""Учебный агент с памятью диалога, журналом и трейсингом."""

import json
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langfuse import propagate_attributes

from tools import TOOL_SCHEMAS, execute_tool


SYSTEM_PROMPT = """Ты учебный помощник по Python. Отвечай кратко, на русском.
Поддерживаются темы: lists (списки), dicts (словари), loops (циклы), functions (функции).
Для объяснения темы обязательно вызови get_topic_info, для упражнения — get_exercise,
для плана занятий или его пересчёта — make_study_plan. Если нужны теория и упражнение,
вызови оба инструмента. Сам выбирай подходящие инструменты по смыслу запроса.
Используй результаты инструментов в ответе, не выдумывай их. Не выполняй код из сообщений.
Учитывай историю: если пользователь просит изменить план, возьми тему из предыдущего плана.
Если тема или время для плана неизвестны, задай уточняющий вопрос, не угадывай.
Не вызывай инструменты для приветствий и неподдерживаемых тем.
Получив ошибку инструмента, исправь аргументы или попроси уточнение.
Не показывай пользователю служебные имена инструментов и внутреннюю историю.
"""


class Memory:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions "
                       "(id TEXT PRIMARY KEY, messages TEXT NOT NULL)")

    def load(self, session_id: str) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT messages FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return json.loads(row[0]) if row else []

    def save(self, session_id: str, messages: list[dict]) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO sessions VALUES (?, ?) ON CONFLICT(id) DO UPDATE "
                       "SET messages = excluded.messages",
                       (session_id, json.dumps(messages, ensure_ascii=False)))


class Journal:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        if event == "tool_selected":
            print(f"[tool_selected] {fields['tool']} {fields['arguments']}")
        elif event == "tool_finished":
            print(f"[tool_finished] {fields['tool']} status={fields['status']}")


@contextmanager
def observation(tracer, **kwargs):
    # В локальных тестах tracer=None, поэтому запросы в Langfuse не отправляются.
    if tracer is None:
        yield None
    else:
        with tracer.start_as_current_observation(**kwargs) as span:
            yield span


class StudyAgent:
    def __init__(self, client, model: str, memory: Memory, journal: Journal, tracer):
        self.client, self.model = client, model
        self.memory, self.journal, self.tracer = memory, journal, tracer

    def ask(self, query: str, session_id: str) -> dict:
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session_id):
            raise ValueError("Имя диалога: 1–80 латинских букв, цифр, дефисов или подчёркиваний.")
        if not isinstance(query, str):
            raise ValueError("Запрос должен содержать от 1 до 2000 символов.")
        query = query.strip()
        if not 1 <= len(query) <= 2000:
            raise ValueError("Запрос должен содержать от 1 до 2000 символов.")
        history = self.memory.load(session_id)
        if sum(message["role"] == "user" for message in history) >= 30:
            raise ValueError("В диалоге уже 30 запросов. Начните новый с другим --session.")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                    {"role": "user", "content": query}]
        request_id = uuid4().hex
        started = time.perf_counter()
        fields = {"request_id": request_id, "session_id": session_id}
        self.journal.write("request_started", history_messages=len(history), **fields)
        try:
            with propagate_attributes(session_id=session_id, tags=["zachet-agent"]):
                with observation(self.tracer, name="study-agent", as_type="agent",
                                 input={"query": query}, metadata=fields) as root:
                    result = self._run(messages, fields)
                    if root:
                        root.update(output=result["answer"])
                    trace_id = self.tracer.get_current_trace_id() if self.tracer else None
                    trace_url = self.tracer.get_trace_url() if self.tracer else None
                    # Записываем историю только после полного ответа модели.
                    self.memory.save(session_id, messages[1:])
        except Exception as exc:
            self.journal.write("request_failed", error_type=type(exc).__name__, **fields)
            raise
        result.update(request_id=request_id, session_id=session_id, trace_id=trace_id,
                      trace_url=trace_url, history_messages=len(history),
                      seconds=round(time.perf_counter() - started, 3))
        self.journal.write("request_finished", trace_id=trace_id, tools=len(result["tool_calls"]),
                           seconds=result["seconds"], **fields)
        return result

    def _run(self, messages: list[dict], fields: dict) -> dict:
        calls = []
        usage = {"input": 0, "output": 0, "total": 0}
        for step in range(1, 9):
            with observation(self.tracer, name="yandexgpt", as_type="generation", model=self.model,
                             input=messages.copy(), model_parameters={"temperature": 0, "max_tokens": 1800}) as span:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=TOOL_SCHEMAS,
                    tool_choice="auto", temperature=0, max_tokens=1800,
                )
                if not response.choices:
                    raise RuntimeError("API не вернул ответ модели.")
                choice = response.choices[0]
                message = choice.message
                # Для следующего запроса оставляем только нужные API поля сообщения.
                item = {"role": "assistant"}
                if message.content:
                    item["content"] = message.content
                if message.tool_calls:
                    item["tool_calls"] = [call.model_dump(exclude_none=True) for call in message.tool_calls]
                tokens = {}
                if response.usage:
                    tokens = {"input": response.usage.prompt_tokens,
                              "output": response.usage.completion_tokens,
                              "total": response.usage.total_tokens}
                    for key, value in tokens.items():
                        usage[key] += value
                if span:
                    span.update(output=item, usage_details=tokens)
            self.journal.write("model_response", step=step, finish_reason=choice.finish_reason,
                               usage=tokens, **fields)
            if choice.finish_reason not in ("stop", "tool_calls"):
                raise RuntimeError("Модель не завершила ответ: " + str(choice.finish_reason))
            if message.tool_calls:
                if len(calls) + len(message.tool_calls) > 12:
                    raise RuntimeError("Превышен лимит вызовов инструментов.")
                messages.append(item)
                for call in message.tool_calls:
                    name = call.function.name
                    self.journal.write("tool_selected", tool=name, arguments=call.function.arguments,
                                       tool_call_id=call.id, **fields)
                    with observation(self.tracer, name=name, as_type="tool") as span:
                        arguments, result = execute_tool(name, call.function.arguments)
                        if span:
                            span.update(input=arguments, output=result,
                                        level="ERROR" if "error" in result else "DEFAULT")
                    status = "error" if "error" in result else "ok"
                    self.journal.write("tool_finished", tool=name, result=result, status=status,
                                       tool_call_id=call.id, **fields)
                    calls.append({"name": name, "arguments": arguments, "result": result, "status": status})
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(result, ensure_ascii=False)})
                continue
            if not message.content or not message.content.strip():
                raise RuntimeError("Модель вернула пустой ответ.")
            messages.append(item)
            return {"answer": message.content, "tool_calls": calls, "usage": usage, "model_calls": step}
        raise RuntimeError("Агент не завершил запрос за 8 шагов.")
