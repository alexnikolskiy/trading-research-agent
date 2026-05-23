"""State графа — единый типизированный объект, который ходит между всеми узлами.

Напоминание о том, как устроен State в LangGraph:

* State — это одно строго типизированное хранилище, общее для всех узлов.
* Узел никогда не меняет state на месте; он ВОЗВРАЩАЕТ частичное обновление
  (небольшой dict), а применяет его сам LangGraph.
* По умолчанию возвращённое поле ПЕРЕЗАПИСЫВАЕТ старое значение. Изменить это
  поведение слияния можно через *reducer*. Ниже мы используем ровно один reducer
  (``failure_feedback``), чтобы НАКАПЛИВАТЬ обратную связь между попытками, а не
  затирать её.
"""

import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict):
    """Все данные, которые Trading Research Agent передаёт между узлами.

    Структурные объекты (Hypothesis, BacktestResult, ...) храним здесь как
    обычные ``dict`` через ``.model_dump()`` — так весь state легко печатать и
    сериализовать в JSON. Сами Pydantic-модели лежат в ``schemas.py``.
    """

    # --- идентификация прогона (заполняется из файла со сделками) ---
    bot_id: str
    strategy_name: str
    period_start: str
    period_end: str

    # --- сырые входные данные + вычисленная аналитическая сводка ---
    trades: list[dict]
    baseline_metrics: dict
    evidence_pack: dict

    # --- память исследований + гипотезы ---
    research_memory_summary: dict
    generated_hypotheses: list[dict]
    deduplicated_hypotheses: list[dict]

    # --- этап бэктеста ---
    backtest_results: list[dict]
    backtest_winners: list[dict]

    # --- этап forward-теста ---
    forward_results: list[dict]
    forward_winners: list[dict]

    # --- бюджет цикла / счётчики ---
    generation_attempt: int
    max_generation_attempts: int
    backtest_runs_used: int
    max_backtest_runs: int
    total_hypotheses_generated: int  # накопительно по всем попыткам генерации

    # ДЕМО REDUCER: ``operator.add`` склеивает списки, поэтому каждый разбор провалов
    # ДОБАВЛЯЕТСЯ в историю обратной связи, а не заменяет её. Все остальные поля
    # используют поведение по умолчанию — «перезапись».
    failure_feedback: Annotated[list[dict], operator.add]

    # --- финальный статус / результат ---
    status: str
    stop_reason: str | None
    report_path: str | None


def build_initial_state() -> ResearchState:
    """Стартовый State для прогона.

    Поля идентификации — это заглушки: ``load_period_data`` перезапишет их из
    файла с примером данных. Счётчики/списки начинаются пустыми, чтобы у reducer
    и логики бюджета цикла была чистая база для накопления.
    """
    return ResearchState(
        bot_id="",
        strategy_name="",
        period_start="",
        period_end="",
        trades=[],
        baseline_metrics={},
        evidence_pack={},
        research_memory_summary={},
        generated_hypotheses=[],
        deduplicated_hypotheses=[],
        backtest_results=[],
        backtest_winners=[],
        forward_results=[],
        forward_winners=[],
        generation_attempt=0,
        max_generation_attempts=2,  # одной повторной попытки для MVP достаточно
        backtest_runs_used=0,
        max_backtest_runs=8,
        total_hypotheses_generated=0,
        failure_feedback=[],
        status="pending",
        stop_reason=None,
        report_path=None,
    )
