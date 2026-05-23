"""Структурные модели данных (schema-guided reasoning).

Эти Pydantic-модели описывают *важные* объекты, которыми оперирует агент:
гипотезы, результаты бэктеста, решения, результаты forward-теста и финальный
отчёт. Использовать схемы (вместо свободных dict) — ключевая идея: LLM
может *предлагать и объяснять*, но детерминированный код проверяет схему и решает
прохождение гейтов по числам.

В State графа (см. ``state.py``) мы храним эти объекты как обычные ``dict``,
чтобы весь state оставался простым и сериализуемым в JSON. Паттерн такой:

    obj = Hypothesis(...)        # построить + провалидировать через Pydantic
    state_value = obj.model_dump()   # положить обычный dict в State

То есть Pydantic даёт валидацию и понятные имена полей, а State остаётся
лёгким для печати, логирования и будущих чекпойнтов.
"""

from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Hypothesis + её DSL (крошечный «предметный язык» для одного изменения стратегии)
# --------------------------------------------------------------------------- #
class DSLCondition(BaseModel):
    """Когда применяется это изменение? напр. close_drift_3 < -1.0"""

    metric: str  # имя поля сделки, напр. "close_drift_3"
    operator: Literal["<", "<=", ">", ">=", "=="]
    value: float


class DSLAction(BaseModel):
    """Что делает изменение? напр. отложить вход на 2 бара."""

    type: str  # напр. "delay_entry", "skip_entry", "reduce_dca", "fail_fast_exit"
    # Произвольные параметры действия (на сколько отложить, лимит DCA и т.п.).
    params: dict = Field(default_factory=dict)


class HypothesisDSL(BaseModel):
    """Машиночитаемая форма гипотезы: условие + действие.

    В продакшене именно этот DSL компилировался бы в реальное изменение конфига
    стратегии. Здесь он нужен только детерминированному tool бэктеста, чтобы
    понять, какие сделки затронула бы гипотеза.
    """

    change_type: str  # верхнеуровневая категория, повторяет action.type
    condition: DSLCondition
    action: DSLAction


class Hypothesis(BaseModel):
    """Одна идея по улучшению стратегии."""

    hypothesis_id: str
    title: str
    hypothesis_class: str  # напр. "entry_delay", "dca_control", "exit_rule"
    target_problem: str
    expected_effect: str
    dsl: HypothesisDSL
    tags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Результаты проверки гипотезы
# --------------------------------------------------------------------------- #
class BacktestResult(BaseModel):
    """Детерминированный результат бэктеста для одной гипотезы (*дельты* метрик)."""

    hypothesis_id: str
    matched_losing_trades: int  # сколько убыточных сделок затронуло бы изменение
    pnl_delta_pct: float
    max_drawdown_delta_pct: float  # отрицательное = просадка улучшилась
    trade_count_delta_pct: float
    notes: str = ""


class EvaluationDecision(BaseModel):
    """Результат применения детерминированных гейтов к одному BacktestResult."""

    hypothesis_id: str
    decision: Literal["pass", "fail"]
    failed_gates: list[str] = Field(default_factory=list)
    reason: str = ""


class ForwardTestResult(BaseModel):
    """Детерминированный результат paper/forward-теста для одного кандидата."""

    hypothesis_id: str
    candidate_pnl_delta_pct: float
    candidate_expectancy_delta_pct: float
    max_drawdown_delta_pct: float
    trade_count_delta_pct: float
    passed: bool = False
    failed_gates: list[str] = Field(default_factory=list)
    source: Literal["sample_file", "simulated"] = "simulated"


# --------------------------------------------------------------------------- #
# Финальный отчёт
# --------------------------------------------------------------------------- #
class FinalReportSummary(BaseModel):
    """Всё, что нужно финальному Markdown-отчёту, в одном провалидированном объекте."""

    bot_id: str
    strategy_name: str
    period_start: str
    period_end: str
    status: str
    stop_reason: str | None = None

    generation_attempts_used: int
    backtest_runs_used: int

    total_hypotheses_generated: int
    backtest_winner_ids: list[str] = Field(default_factory=list)
    forward_winner_ids: list[str] = Field(default_factory=list)

    # Human-in-the-loop: MVP только *рекомендует*; реальные изменения одобряет человек.
    recommended_for_human_review: list[str] = Field(default_factory=list)
