"""Детерминированные tools + небольшие хелперы для файлов.

Главный «tool» — :func:`run_dummy_backtest`. В агентной версии это ровно та
функция, которую LLM вызывал бы через ReAct-цикл; здесь мы вызываем её напрямую
из узла. Она полностью детерминирована: одинаковый вход -> одинаковый выход, без
LLM и без сети. Главный принцип:

    LLM может предлагать и объяснять.
    Детерминированный код проверяет схему и решает прохождение по метрикам.

Как «работает» dummy-бэктест:

1. Читаем DSL-условие гипотезы (напр. ``close_drift_3 < -1.0``).
2. Находим УБЫТОЧНЫЕ сделки, чьи поля удовлетворяют условию, — это те сделки,
   которые затронуло бы изменение.
3. Считаем, что изменение возвращает фиксированную долю (:data:`RESCUE_FRACTION`)
   этих убытков, и превращаем её в дельты PnL / просадки / числа сделок.

Так гипотеза, бьющая по доминирующему паттерну убытков (много совпавших сделок),
даёт большое улучшение и проходит гейты, а гипотеза по редкому паттерну даёт
крошечное улучшение и не проходит. Никакой случайности.
"""

import json
import operator
from pathlib import Path

from .schemas import BacktestResult, ForwardTestResult

# --------------------------------------------------------------------------- #
# Пути (вычисляются от этого файла, поэтому работают независимо от того, откуда
# вы запускаете):
#   src/trading_research_agent/tools.py -> parents[1] == корень репозитория
# --------------------------------------------------------------------------- #
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = REPO_ROOT / "reports"

# Настроечные «ручки» детерминированной симуляции (dummy-значения для MVP).
RESCUE_FRACTION = 0.6  # доля совпавшего убытка, которую изменение «спасает»


def load_json(path: Path) -> dict:
    """Прочитать JSON-файл и вернуть dict. Маленький хелпер для узлов."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------------------------------- #
# Интерпретатор DSL-условия
# --------------------------------------------------------------------------- #
_OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}


def _condition_matches(condition: dict, trade: dict) -> bool:
    """Удовлетворяет ли сделка DSL-условию вида ``close_drift_3 < -1.0``?"""
    metric = condition["metric"]
    if metric not in trade or trade[metric] is None:
        return False
    compare = _OPERATORS[condition["operator"]]
    return bool(compare(trade[metric], condition["value"]))


def _trade_count_effect(change_type: str, n_matched: int, total_trades: int) -> float:
    """Насколько изменение сдвигает число сделок (в процентах), детерминированно.

    Зависит от типа изменения:

    * ``skip_entry`` — пропускает вход полностью, убирает все совпавшие сделки;
    * ``delay_entry`` / ``entry_delay`` — реально пропускается лишь часть (~30%)
      совпавших входов;
    * остальные (``reduce_dca``, ``fail_fast_exit`` и т.п.) число сделок не меняют.

    Args:
        change_type: тип изменения из DSL гипотезы.
        n_matched: сколько сделок попало под условие гипотезы.
        total_trades: всего сделок за период.

    Returns:
        Дельта числа сделок в процентах (отрицательная = сделок стало меньше).
    """
    if total_trades == 0:
        return 0.0
    if change_type == "skip_entry":
        # Пропуск входа полностью убирает эти сделки.
        return -round(n_matched / total_trades * 100, 2)
    if change_type in ("delay_entry", "entry_delay"):
        # Задержка приводит к пропуску лишь ~30% совпавших входов.
        return -round(n_matched / total_trades * 100 * 0.3, 2)
    # reduce_dca / fail_fast_exit / правила выхода не меняют число сделок.
    return 0.0


# --------------------------------------------------------------------------- #
# TOOL 1: dummy-бэктест
# --------------------------------------------------------------------------- #
def run_dummy_backtest(
    hypothesis: dict, trades: list[dict], baseline_metrics: dict
) -> dict:
    """Детерминированно оценить дельты метрик для одной гипотезы.

    Args:
        hypothesis: гипотеза как dict (обязана содержать ``dsl``).
        trades: список сделок (dict) за период.
        baseline_metrics: результат аналитической сводки (gross_pnl_abs и т.п.).

    Returns:
        :class:`BacktestResult` в виде dict.
    """
    dsl = hypothesis["dsl"]
    condition = dsl["condition"]
    change_type = dsl["change_type"]

    # 1) Убыточные сделки, чьи поля совпадают с условием гипотезы.
    matched = [
        trade
        for trade in trades
        if not trade.get("is_win", False) and _condition_matches(condition, trade)
    ]
    matched_loss = sum(abs(trade["pnl"]) for trade in matched if trade.get("pnl", 0) < 0)

    # 2) Возвращаем фиксированную долю этих убытков.
    rescued_pnl = matched_loss * RESCUE_FRACTION

    # 3) Переводим в дельты относительно baseline. Улучшение PnL меряем
    #    относительно валового объёма PnL — так процент стабилен и понятен.
    gross = baseline_metrics.get("gross_pnl_abs") or 1.0
    pnl_delta_pct = round(rescued_pnl / gross * 100, 2)

    # Просадка улучшается вместе со спасёнными убытками (отрицательная дельта =
    # лучше), с ограничением сверху.
    drawdown = baseline_metrics.get("max_drawdown") or 1.0
    max_drawdown_delta_pct = -round(min(rescued_pnl / drawdown * 100, 60.0), 2)

    total_trades = baseline_metrics.get("total_trades") or 0
    trade_count_delta_pct = _trade_count_effect(change_type, len(matched), total_trades)

    result = BacktestResult(
        hypothesis_id=hypothesis["hypothesis_id"],
        matched_losing_trades=len(matched),
        pnl_delta_pct=pnl_delta_pct,
        max_drawdown_delta_pct=max_drawdown_delta_pct,
        trade_count_delta_pct=trade_count_delta_pct,
        notes=(
            f"Matched {len(matched)} losing trade(s) "
            f"(loss={matched_loss:.0f}); recovered {RESCUE_FRACTION:.0%} via "
            f"'{change_type}'."
        ),
    )
    return result.model_dump()


# --------------------------------------------------------------------------- #
# TOOL 2: dummy paper/forward-тест
# --------------------------------------------------------------------------- #
def run_dummy_forward_test(hypothesis: dict, forward_results_map: dict) -> dict:
    """Найти (или сымитировать) результат paper/forward-теста для кандидата.

    Args:
        hypothesis: гипотеза (dict).
        forward_results_map: блок ``results`` из sample_forward_results.json,
            ключ — hypothesis_id.

    Returns:
        :class:`ForwardTestResult` в виде dict (гейты применяются позже).
    """
    hid = hypothesis["hypothesis_id"]

    if hid in forward_results_map:
        raw = forward_results_map[hid]
        source = "sample_file"
    else:
        # Детерминированный запасной вариант, чтобы tool никогда не падал на
        # неизвестном id: выводим маленькие повторяемые числа из хеша id.
        seed = sum(ord(char) for char in hid)
        raw = {
            "candidate_pnl_delta_pct": round((seed % 5) - 1.0, 2),
            "candidate_expectancy_delta_pct": round((seed % 3) - 1.0, 2),
            "max_drawdown_delta_pct": round((seed % 4) - 1.0, 2),
            "trade_count_delta_pct": -float(seed % 10),
        }
        source = "simulated"

    result = ForwardTestResult(
        hypothesis_id=hid,
        candidate_pnl_delta_pct=raw["candidate_pnl_delta_pct"],
        candidate_expectancy_delta_pct=raw["candidate_expectancy_delta_pct"],
        max_drawdown_delta_pct=raw["max_drawdown_delta_pct"],
        trade_count_delta_pct=raw["trade_count_delta_pct"],
        source=source,
    )
    return result.model_dump()
