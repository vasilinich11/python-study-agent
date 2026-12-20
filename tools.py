"""Справка, упражнение и учебный план по четырём темам Python."""

from math import ceil
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class TopicArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    topic: Literal["lists", "dicts", "loops", "functions"] = Field(
        description="Тема: lists — списки, dicts — словари, loops — циклы, functions — функции."
    )


class PlanArgs(TopicArgs):
    minutes_per_day: int = Field(ge=10, le=120, description="Минут в день, от 10 до 120.")


CATALOG = {
    "lists": {
        "title": "Списки",
        "summary": "Список — изменяемая упорядоченная коллекция. Индексы начинаются с 0. "
        "append добавляет элемент в конец, len возвращает длину, срез создаёт новый список.",
        "example": "numbers = [2, 4]\nnumbers.append(6)\nprint(numbers[0])  # 2",
        "exercise": "Из списка [3, 8, 1, 6, 4] создайте новый список только с чётными числами. "
        "Исходный список не меняйте.",
        "expected": "[8, 6, 4]",
        "steps": [("Индексы и срезы", 20), ("Добавление и удаление", 20),
                  ("Перебор и фильтрация", 30), ("Самостоятельная практика", 20)],
    },
    "dicts": {
        "title": "Словари",
        "summary": "Словарь хранит пары ключ–значение. Ключи уникальны и должны быть хешируемыми. "
        "get позволяет получить значение с запасным вариантом, items — перебрать пары.",
        "example": "scores = {'Анна': 5}\nprint(scores.get('Анна', 0))  # 5",
        "exercise": "Подсчитайте частоту слов в списке ['кот', 'дом', 'кот', 'мир', 'дом', 'кот']. "
        "Результат сохраните в словарь.",
        "expected": "{'кот': 3, 'дом': 2, 'мир': 1}",
        "steps": [("Ключи и значения", 20), ("get и обновление", 20),
                  ("Перебор items", 20), ("Подсчёт частот", 30)],
    },
    "loops": {
        "title": "Циклы",
        "summary": "for перебирает элементы коллекции, while повторяет действия, пока условие истинно. "
        "break завершает цикл, continue переходит к следующей итерации.",
        "example": "for number in range(1, 4):\n    print(number)  # 1, затем 2, затем 3",
        "exercise": "С помощью цикла найдите сумму чисел от 1 до 10 включительно. Не используйте sum.",
        "expected": "55",
        "steps": [("for и range", 20), ("while и условия", 20),
                  ("break и continue", 10), ("Практика с накоплением суммы", 20)],
    },
    "functions": {
        "title": "Функции",
        "summary": "Функция объединяет повторяемые действия. def объявляет функцию, параметры "
        "принимают входные данные, return возвращает результат. print только выводит текст.",
        "example": "def double(number):\n    return number * 2\n\nprint(double(4))  # 8",
        "exercise": "Напишите функцию is_even(number), которая возвращает True для чётного "
        "целого числа и False для нечётного.",
        "expected": "is_even(4) == True; is_even(5) == False",
        "steps": [("Объявление и вызов", 20), ("Параметры", 20),
                  ("Возвращаемое значение", 20), ("Написание и проверка функций", 40)],
    },
}


def get_topic_info(topic: str) -> dict:
    data = CATALOG[topic]
    return {"topic": topic, "title": data["title"], "summary": data["summary"],
            "example": data["example"]}


def get_exercise(topic: str) -> dict:
    data = CATALOG[topic]
    return {"topic": topic, "title": data["title"], "task": data["exercise"],
            "expected_result": data["expected"]}


def make_study_plan(topic: str, minutes_per_day: int) -> dict:
    """Распределяет учебные блоки по дням с заданным лимитом минут."""
    data = CATALOG[topic]
    days = []
    for title, duration in data["steps"]:
        remaining = duration
        while remaining:
            if not days or days[-1]["minutes"] == minutes_per_day:
                days.append({"day": len(days) + 1, "minutes": 0, "activities": []})
            day = days[-1]
            # Длинный блок переносится на следующий день по частям.
            portion = min(remaining, minutes_per_day - day["minutes"])
            day["activities"].append({"title": title, "minutes": portion})
            day["minutes"] += portion
            remaining -= portion
    total = sum(duration for _, duration in data["steps"])
    return {"topic": topic, "title": data["title"], "minutes_per_day": minutes_per_day,
            "total_minutes": total, "total_days": ceil(total / minutes_per_day), "days": days}


# Агент может вызвать только функции из этого словаря.
TOOLS = {
    "get_topic_info": (TopicArgs, get_topic_info, "Получить краткую теорию и пример кода по теме Python."),
    "get_exercise": (TopicArgs, get_exercise, "Подобрать практическое упражнение по теме Python."),
    "make_study_plan": (PlanArgs, make_study_plan, "Рассчитать план изучения темы Python по минутам в день."),
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": name, "description": description,
                                       "parameters": schema.model_json_schema()}}
    for name, (schema, _, description) in TOOLS.items()
]


def execute_tool(name: str, arguments: str) -> tuple[dict, dict]:
    """Проверяет JSON-аргументы, затем вызывает разрешённую функцию."""
    if name not in TOOLS:
        return {}, {"error": "Неизвестный инструмент. Используй только объявленные tools."}
    schema, function, _ = TOOLS[name]
    if len(arguments) > 4000:
        return {}, {"error": "Слишком длинные аргументы инструмента."}
    try:
        parsed = schema.model_validate_json(arguments).model_dump()
    except ValidationError:
        return {}, {"error": "Неверные аргументы. Проверь тему, поля и минуты по схеме инструмента."}
    return parsed, function(**parsed)
