"""Юнит-тесты report.py.

E2e-тест прогоняет только один исход (есть forward-кандидаты). Здесь проверяем
все три ветки выбора ``stop_reason`` в ``build_report_summary`` и что
``save_report`` действительно пишет файл.
"""

from trading_research_agent.report import build_report_summary, save_report
from trading_research_agent.state import build_initial_state


def _state_with(backtest_winners, forward_winners):
    """Стартовый state с подставленными победителями бэктеста / forward-теста."""
    state = build_initial_state()
    state["backtest_winners"] = backtest_winners
    state["forward_winners"] = forward_winners
    return state


def test_summary_when_forward_candidates_found():
    state = _state_with([{"hypothesis_id": "H1"}], [{"hypothesis_id": "H1"}])
    summary = build_report_summary(state)
    assert summary.stop_reason == "forward_candidates_ready_for_review"
    assert summary.recommended_for_human_review == ["H1"]


def test_summary_when_backtest_winner_fails_forward():
    state = _state_with([{"hypothesis_id": "H1"}], [])
    summary = build_report_summary(state)
    assert summary.stop_reason == "no_candidate_passed_forward_gate"
    assert summary.recommended_for_human_review == []


def test_summary_when_no_winners():
    state = _state_with([], [])
    summary = build_report_summary(state)
    assert summary.stop_reason == "no_viable_hypothesis_within_budget"


def test_save_report_writes_markdown_file():
    path = save_report("# hello\n")
    assert path.exists()
    assert path.suffix == ".md"
    assert path.read_text(encoding="utf-8") == "# hello\n"
