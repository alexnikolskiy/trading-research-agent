"""End-to-end и юнит-тесты для MVP Trading Research Agent.

Запуск из корня репозитория:  python -m pytest
(pyproject.toml добавляет ``src`` на путь импорта, поэтому ни установка, ни
PYTHONPATH не нужны.)
"""

from pathlib import Path

from trading_research_agent import build_graph, build_initial_state
from trading_research_agent.generation import propose_hypotheses
from trading_research_agent.graph import route_after_backtest
from trading_research_agent.tools import run_dummy_backtest


# --------------------------------------------------------------------------- #
# End-to-end: весь граф отрабатывает на dummy-данных и пишет отчёт.
# --------------------------------------------------------------------------- #
def test_graph_runs_end_to_end():
    graph = build_graph()
    final = graph.invoke(build_initial_state())

    # Прогон завершился штатно и с указанной причиной остановки.
    assert final["status"] == "completed"
    assert final["stop_reason"] is not None

    # Первый набор провалился, поэтому агент сделал цикл и сгенерировал второй.
    assert final["generation_attempt"] == 2

    # Попытка 2 дала хотя бы одного победителя бэктеста...
    assert len(final["backtest_winners"]) >= 1
    # ...и ровно один из них прошёл более строгий forward-гейт (H201).
    assert [hypothesis["hypothesis_id"] for hypothesis in final["forward_winners"]] == ["H201"]

    # Markdown-отчёт записан и реально существует на диске.
    assert final["report_path"] is not None
    report_path = Path(final["report_path"])
    assert report_path.exists()
    assert report_path.suffix == ".md"

    report = report_path.read_text(encoding="utf-8")
    assert "# Trading Research Report" in report
    assert "Recommended for human review" in report


def test_failure_feedback_accumulates():
    """Reducer должен сохранить провалившуюся первую попытку в истории."""
    final = build_graph().invoke(build_initial_state())
    assert len(final["failure_feedback"]) >= 1
    assert final["failure_feedback"][0]["attempt"] == 1


# --------------------------------------------------------------------------- #
# Юнит: tool бэктеста детерминирован и различает сильные/слабые гипотезы.
# --------------------------------------------------------------------------- #
def test_backtest_tool_is_deterministic_and_discriminating():
    state = build_initial_state()
    graph = build_graph()
    # Прогонять часть графа ради сделок + baseline избыточно; берём данные,
    # которые нужны tool, напрямую из результата полного прогона.
    final = graph.invoke(state)
    trades = final["trades"]
    baseline = final["baseline_metrics"]

    strong = propose_hypotheses({}, attempt=2, failure_feedback=[])[0]  # H201
    weak = propose_hypotheses({}, attempt=1, failure_feedback=[])[1]  # H102

    r1 = run_dummy_backtest(strong.model_dump(), trades, baseline)
    r2 = run_dummy_backtest(strong.model_dump(), trades, baseline)
    assert r1 == r2  # детерминизм: одинаковый вход -> одинаковый выход

    weak_result = run_dummy_backtest(weak.model_dump(), trades, baseline)
    # Сильная гипотеза проходит PnL-гейт; слабая — нет.
    assert r1["pnl_delta_pct"] >= 3.0
    assert weak_result["pnl_delta_pct"] < 3.0


# --------------------------------------------------------------------------- #
# Юнит: ветка «сдаться» в роутере достижима.
# --------------------------------------------------------------------------- #
def test_router_gives_up_when_no_attempts_left():
    state = build_initial_state()
    state["backtest_winners"] = []
    state["generation_attempt"] = 2
    state["max_generation_attempts"] = 2  # попыток не осталось
    assert route_after_backtest(state) == "generate_final_report"


def test_router_retries_when_attempts_remain():
    state = build_initial_state()
    state["backtest_winners"] = []
    state["generation_attempt"] = 1
    state["max_generation_attempts"] = 2  # осталась одна попытка
    assert route_after_backtest(state) == "reflect_on_backtest_failures"
