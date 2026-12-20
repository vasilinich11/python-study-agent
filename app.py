"""Запуск: python app.py demo или python app.py chat --session exam."""

import argparse
import json
import os
import time
from contextlib import ExitStack
from getpass import getpass
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from langfuse import Langfuse
from openai import OpenAI

from agent import Journal, Memory, StudyAgent


BASE = Path(__file__).resolve().parent
CASES = [
    {"id": "theory", "query": "Объясни списки в Python и покажи короткий пример.",
     "expected": {"get_topic_info": {"topic": "lists"}}},
    {"id": "exercise", "query": "Дай практическое упражнение на словари Python.",
     "expected": {"get_exercise": {"topic": "dicts"}}},
    {"id": "plan", "query": "Составь план изучения функций Python. У меня 25 минут в день.",
     "expected": {"make_study_plan": {"topic": "functions", "minutes_per_day": 25}}},
    {"id": "two_tools", "query": "Кратко объясни циклы Python и дай упражнение на них.",
     "expected": {"get_topic_info": {"topic": "loops"}, "get_exercise": {"topic": "loops"}}},
    {"id": "memory_start", "dialog": "memory", "query": "Составь план изучения списков Python по 25 минут в день.",
     "expected": {"make_study_plan": {"topic": "lists", "minutes_per_day": 25}}},
    {"id": "memory_followup", "dialog": "memory", "query": "Пересчитай этот план: теперь у меня по 40 минут в день.",
     "expected": {"make_study_plan": {"topic": "lists", "minutes_per_day": 40}}},
    {"id": "greeting", "query": "Привет!", "expected": {}},
]


def build_clients(*, prompt: bool = True):
    load_dotenv(BASE / ".env")
    required = ("YANDEX_API_KEY", "YANDEX_FOLDER_ID", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
    for name in required:
        if not os.getenv(name) and prompt:
            value = getpass(f"{name} (скрытый ввод): ").strip()
            if value:
                os.environ[name] = value
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError("Не настроены: " + ", ".join(missing) + ". Используйте .env.example.")
    base_url = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    if not base_url.startswith("https://"):
        raise ValueError("LANGFUSE_BASE_URL должен использовать HTTPS.")
    # При ошибке ExitStack закроет уже созданные подключения.
    with ExitStack() as cleanup:
        tracer = Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
                          secret_key=os.environ["LANGFUSE_SECRET_KEY"], base_url=base_url,
                          timeout=20)
        cleanup.callback(tracer.shutdown)
        if not tracer.auth_check():
            raise RuntimeError("Langfuse не подтвердил доступ. Проверьте ключи и адрес проекта.")
        folder = os.environ["YANDEX_FOLDER_ID"]
        model_alias = os.getenv("YANDEX_MODEL", "yandexgpt/rc")
        model = f"gpt://{folder}/{model_alias}"
        http_client = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"))
        cleanup.callback(http_client.close)
        client = OpenAI(api_key=os.environ["YANDEX_API_KEY"], project=folder,
                        base_url="https://ai.api.cloud.yandex.net/v1", timeout=60, max_retries=0,
                        http_client=http_client)
        cleanup.pop_all()  # При успехе подключения закроются в finally после работы.
        return client, model, tracer


def verify_traces(tracer, rows: list[dict]) -> list[dict]:
    """Проверяет корневой запрос, сессию и вложенные вызовы в Langfuse."""
    verified = []
    tracer.flush()
    for row in rows:
        trace = None
        for attempt in range(6):
            try:
                trace = tracer.api.observations.get_many(
                    trace_id=row["trace_id"], fields="core,basic", limit=100,
                )
                types = [item.type for item in trace.data]
                roots = [item for item in trace.data if item.type == "AGENT"
                         and item.name == "study-agent" and item.parent_observation_id is None]
                children = [item for item in trace.data if item.type in ("GENERATION", "TOOL")]
                if (len(roots) == 1 and roots[0].session_id == row["session_id"]
                        and types.count("GENERATION") == row["model_calls"]
                        and types.count("TOOL") == len(row["tool_calls"])
                        and all(item.parent_observation_id == roots[0].id for item in children)):
                    break
            except Exception:
                pass  # Данные могут появиться на сервере с задержкой.
            time.sleep(2)
        else:
            raise RuntimeError("Langfuse пока не подтвердил полный трейс " + row["trace_id"])
        verified.append({"case_id": row["case_id"], "trace_id": row["trace_id"],
                         "observations": len(trace.data), "verified": True})
    return verified


def run_demo(client, model: str, tracer) -> dict:
    run_id = "exam-" + uuid4().hex[:12]
    memory_path = BASE / "runtime" / run_id / "memory.sqlite3"
    journal = Journal(BASE / "agent_log.jsonl")
    rows = []
    for case in CASES:
        session_id = f"{run_id}-{case.get('dialog', case['id'])}"
        # Новый агент на каждом ходе загружает историю из SQLite.
        agent = StudyAgent(client, model, Memory(memory_path), journal, tracer)
        print(f"\n[{case['id']}] {case['query']}", flush=True)
        result = agent.ask(case["query"], session_id)
        actual = {call["name"]: call["arguments"] for call in result["tool_calls"]}
        correct = (actual == case["expected"] and len(actual) == len(result["tool_calls"])
                   and all(call["status"] == "ok" for call in result["tool_calls"]))
        memory_ok = result["history_messages"] > 0 if case["id"] == "memory_followup" else True
        rows.append({"case_id": case["id"], "query": case["query"], "expected": case["expected"],
                     "routing_correct": correct, "memory_check": memory_ok, **result})
        print(result["answer"], flush=True)
        print(f"Выбор инструментов: {'OK' if correct else 'ОШИБКА'}; {result['trace_url']}", flush=True)
    verified = verify_traces(tracer, rows)
    report = {
        "run_id": run_id, "provider": "Yandex AI Studio",
        "model": os.getenv("YANDEX_MODEL", "yandexgpt/rc"),
        "routing_accuracy": sum(row["routing_correct"] for row in rows) / len(rows),
        "all_checks_passed": all(row["routing_correct"] and row["memory_check"] for row in rows),
        "traces_verified": verified, "cases": rows,
    }
    temporary = BASE / "results.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(BASE / "results.json")
    return report


def main():
    parser = argparse.ArgumentParser(description="Зачёт: учебный агент с тремя инструментами")
    parser.add_argument("mode", choices=["demo", "chat"])
    parser.add_argument("--session", default="exam", help="Имя диалога для сохранения контекста")
    args = parser.parse_args()
    client = tracer = None
    try:
        client, model, tracer = build_clients()
        if args.mode == "demo":
            report = run_demo(client, model, tracer)
            print(f"\nТочность выбора инструментов: {report['routing_accuracy']:.0%}")
            print("Результаты: results.json; журнал: agent_log.jsonl")
            if not report["all_checks_passed"]:
                raise RuntimeError("Не все демонстрационные проверки прошли. Посмотрите results.json.")
        else:
            agent = StudyAgent(client, model, Memory(BASE / "runtime" / "chat.sqlite3"),
                               Journal(BASE / "agent_log.jsonl"), tracer)
            print("Темы: списки, словари, циклы, функции. Выход: /exit. Не вводите секреты и личные данные.")
            while True:
                query = input("Вы: ").strip()
                if query == "/exit":
                    break
                if not query:
                    continue
                try:
                    result = agent.ask(query, args.session)
                    print("Агент:", result["answer"])
                    print("Трейс:", result["trace_url"])
                except ValueError as exc:
                    print(exc)
                finally:
                    tracer.flush()
    except (KeyboardInterrupt, EOFError):
        print("\nРабота остановлена.")
    except Exception as exc:
        # Сообщения HTTP-ошибок могут содержать ключи, поэтому выводим только тип.
        if isinstance(exc, (ValueError, RuntimeError)):
            print("Ошибка:", str(exc))
        else:
            print(f"Ошибка {type(exc).__name__}. Проверьте сеть и доступы к сервисам.")
        return 1
    finally:
        if client:
            client.close()
        if tracer:
            tracer.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
