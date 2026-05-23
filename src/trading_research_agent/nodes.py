"""Узлы графа — по одной функции на каждый шаг процесса исследования.

Каждый узел следует контракту LangGraph:

    def node(state: ResearchState) -> dict:
        ...
        return {"some_field": new_value}   # ЧАСТИЧНОЕ обновление, не мутация

LangGraph вмёрживает возвращённый dict в State (по умолчанию перезапись, либо
через reducer для ``failure_feedback`` — см. ``state.py``).

Узлы — это тонкая оркестрация: доменные правила вынесены в ``gates.py``,
генерация гипотез — в ``generation.py``, сборка и запись отчёта — в ``report.py``.

Порядок узлов повторяет методологию поэтапной валидации:
load -> evidence -> memory -> generate -> dedup -> backtest -> evaluate
-> (цикл при провале) / (forward-тест при успехе) -> report.
"""

from .gates import evaluate_backtest_gates, evaluate_forward_gates
from .generation import propose_hypotheses
from .report import build_report_summary, render_report_markdown, save_report
from .schemas import EvaluationDecision
from .state import ResearchState
from .tools import (
    DATA_DIR,
    load_json,
    run_dummy_backtest,
    run_dummy_forward_test,
)


# =========================================================================== #
# УЗЛЫ
# =========================================================================== #
def load_period_data(state: ResearchState) -> dict:
    """Узел 1: загрузить dummy-сделки (и идентификацию прогона) из файла данных."""
    data = load_json(DATA_DIR / "sample_trades.json")
    return {
        "bot_id": data["bot_id"],
        "strategy_name": data["strategy_name"],
        "period_start": data["period_start"],
        "period_end": data["period_end"],
        "trades": data["trades"],
    }


def build_evidence_pack(state: ResearchState) -> dict:
    """Узел 2: построить аналитическую сводку по сделкам за период.

    Считает базовые метрики (число сделок, win-rate, суммарный и валовый PnL,
    максимальную просадку по кривой капитала, средний убыток) и группирует
    убытки по ``entry_reason``, выделяя доминирующий паттерн потерь — именно на
    него нацеливается вторая попытка генерации гипотез.

    Returns:
        Обновление State с ключами ``baseline_metrics`` и ``evidence_pack``.
    """
    trades = state["trades"]
    losers = [trade for trade in trades if not trade["is_win"]]

    total_pnl = round(sum(trade["pnl"] for trade in trades), 2)
    gross_pnl_abs = round(sum(abs(trade["pnl"]) for trade in trades), 2)

    # Простая максимальная просадка по кривой капитала (пик-впадина), в порядке сделок.
    equity = peak = max_dd = 0.0
    for trade in trades:
        equity += trade["pnl"]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    baseline_metrics = {
        "total_trades": len(trades),
        "winning_trades": len(trades) - len(losers),
        "losing_trades": len(losers),
        "win_rate_pct": round(100 * (len(trades) - len(losers)) / max(len(trades), 1), 1),
        "total_pnl": total_pnl,
        "gross_pnl_abs": gross_pnl_abs,
        "max_drawdown": round(max_dd, 2),
        "avg_loss": round(sum(trade["pnl"] for trade in losers) / max(len(losers), 1), 2),
    }

    # Группируем убытки по entry_reason, чтобы найти доминирующую проблему.
    pattern_losses: dict[str, float] = {}
    pattern_counts: dict[str, int] = {}
    for trade in losers:
        reason = trade.get("entry_reason", "unknown")
        pattern_losses[reason] = pattern_losses.get(reason, 0.0) + abs(trade["pnl"])
        pattern_counts[reason] = pattern_counts.get(reason, 0) + 1

    dominant = max(pattern_losses, key=pattern_losses.get) if pattern_losses else None

    evidence_pack = {
        "loss_patterns": [
            {"pattern": reason, "count": pattern_counts[reason], "total_loss": round(loss, 2)}
            for reason, loss in sorted(pattern_losses.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "dominant_loss_pattern": dominant,
        "dominant_loss_amount": round(pattern_losses.get(dominant, 0.0), 2) if dominant else 0.0,
    }
    return {"baseline_metrics": baseline_metrics, "evidence_pack": evidence_pack}


def retrieve_research_memory(state: ResearchState) -> dict:
    """Узел 3: загрузить крошечную память исследований и сделать сводку для отсева повторов."""
    memory = load_json(DATA_DIR / "research_memory.json")
    experiments = memory.get("experiments", [])
    known_tags = sorted({tag for experiment in experiments for tag in experiment.get("tags", [])})
    summary = {
        "experiment_count": len(experiments),
        "known_tags": known_tags,
    }
    return {"research_memory_summary": summary}


def generate_hypothesis_batch(state: ResearchState) -> dict:
    """Узел 4: сгенерировать новый набор структурированных гипотез для этой попытки."""
    attempt = state["generation_attempt"] + 1  # 0 -> 1 на первом проходе, затем -> 2
    hypotheses = propose_hypotheses(
        state["evidence_pack"], attempt, state.get("failure_feedback", [])
    )
    return {
        "generated_hypotheses": [hypothesis.model_dump() for hypothesis in hypotheses],
        "generation_attempt": attempt,
        # счётчик накапливается по всем попыткам (как backtest_runs_used)
        "total_hypotheses_generated": state.get("total_hypotheses_generated", 0) + len(hypotheses),
    }


def deduplicate_against_memory(state: ResearchState) -> dict:
    """Узел 5: отсеять гипотезы, которые уже опробованы раньше.

    Сравнивает теги каждой свежей гипотезы с тегами прошлых экспериментов
    (``research_memory_summary["known_tags"]``). Есть хотя бы одно пересечение —
    считаем идею повтором и пропускаем; так агент не тратит бюджет на уже
    проверенное.

    Returns:
        Обновление State с ключом ``deduplicated_hypotheses`` (оставшиеся идеи).
    """
    known_tags = set(state["research_memory_summary"].get("known_tags", []))
    kept = []
    for hypothesis in state["generated_hypotheses"]:
        if known_tags.intersection(hypothesis.get("tags", [])):
            continue  # уже исследовано в памяти -> пропускаем
        kept.append(hypothesis)
    return {"deduplicated_hypotheses": kept}


def run_backtest_batch(state: ResearchState) -> dict:
    """Узел 6: прогнать бэктест для каждой неповторной гипотезы (в рамках бюджета).

    Вызывает детерминированный инструмент :func:`tools.run_dummy_backtest` для
    каждой гипотезы, пока не исчерпан бюджет прогонов (``max_backtest_runs``).
    Поле ``backtest_results`` относится ТОЛЬКО к текущей попытке (перезаписывается),
    а счётчик ``backtest_runs_used`` накапливается между попытками.

    Returns:
        Обновление State с ключами ``backtest_results`` и ``backtest_runs_used``.
    """
    used = state["backtest_runs_used"]
    budget = state["max_backtest_runs"]
    results = []
    for hypothesis in state["deduplicated_hypotheses"]:
        if used >= budget:
            break  # уважаем бюджет прогонов
        results.append(run_dummy_backtest(hypothesis, state["trades"], state["baseline_metrics"]))
        used += 1
    # backtest_results хранит ТОЛЬКО эту попытку (перезапись); used накапливается.
    return {"backtest_results": results, "backtest_runs_used": used}


def evaluate_backtest_batch(state: ResearchState) -> dict:
    """Узел 7: применить гейты бэктеста; собрать победителей (полные dict гипотез)."""
    by_id = {hypothesis["hypothesis_id"]: hypothesis for hypothesis in state["deduplicated_hypotheses"]}
    winners = []
    for result in state["backtest_results"]:
        passed, _failed = evaluate_backtest_gates(result)
        if passed:
            winners.append(by_id[result["hypothesis_id"]])
    return {"backtest_winners": winners}


def reflect_on_backtest_failures(state: ResearchState) -> dict:
    """Узел 8 (ветка повтора): резюмировать, почему набор провалился и куда смотреть дальше.

    Возвращаемый dict ДОБАВЛЯЕТСЯ к ``failure_feedback`` (reducer), поэтому история
    всех попыток сохраняется для финального отчёта.
    """
    evidence = state["evidence_pack"]
    decisions = []
    for result in state["backtest_results"]:
        _passed, failed_gates = evaluate_backtest_gates(result)
        decisions.append(
            EvaluationDecision(
                hypothesis_id=result["hypothesis_id"],
                decision="fail",
                failed_gates=failed_gates,
                reason=result["notes"],
            ).model_dump()
        )

    feedback_entry = {
        "attempt": state["generation_attempt"],
        "summary": (
            f"Attempt {state['generation_attempt']}: none of "
            f"{len(state['backtest_results'])} tested hypotheses passed the "
            f"backtest gates."
        ),
        "tested_results": state["backtest_results"],
        "decisions": decisions,
        "guidance": (
            f"Target the dominant loss pattern '{evidence.get('dominant_loss_pattern')}' "
            f"(total loss {evidence.get('dominant_loss_amount')}) directly in the next batch."
        ),
    }
    return {"failure_feedback": [feedback_entry]}


def run_forward_test_simulation(state: ResearchState) -> dict:
    """Узел 9 (ветка успеха): paper/forward-тест для каждого победителя бэктеста."""
    forward_map = load_json(DATA_DIR / "sample_forward_results.json").get("results", {})
    results = [run_dummy_forward_test(hypothesis, forward_map) for hypothesis in state["backtest_winners"]]
    return {"forward_results": results}


def evaluate_forward_results(state: ResearchState) -> dict:
    """Узел 10: применить forward-гейты; собрать финальных кандидатов."""
    by_id = {hypothesis["hypothesis_id"]: hypothesis for hypothesis in state["backtest_winners"]}
    updated_results = []
    winners = []
    for result in state["forward_results"]:
        passed, failed_gates = evaluate_forward_gates(result)
        result = {**result, "passed": passed, "failed_gates": failed_gates}
        updated_results.append(result)
        if passed:
            winners.append(by_id[result["hypothesis_id"]])
    return {"forward_results": updated_results, "forward_winners": winners}


def generate_final_report(state: ResearchState) -> dict:
    """Узел 11: собрать сводку, отрисовать и записать Markdown-отчёт.

    Вся report-логика (решение статуса, сборка сводки, рендеринг, запись) живёт в
    ``report.py``; узел только оркестрирует и возвращает обновление State.
    """
    summary = build_report_summary(state)
    path = save_report(render_report_markdown(state, summary))
    return {
        "status": summary.status,
        "stop_reason": summary.stop_reason,
        "report_path": str(path),
    }
