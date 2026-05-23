"""Юнит-тесты гейтов — детерминированных правил pass/fail.

Эти правила применяются в нескольких узлах, но их детальный результат
(прошёл / какие гейты провалены) e2e-тест напрямую не проверяет — поэтому тестим
их отдельно.
"""

from trading_research_agent.gates import evaluate_backtest_gates, evaluate_forward_gates


def _backtest_result(pnl=10.0, drawdown=-5.0, trades=-5.0):
    """Результат бэктеста, который по умолчанию проходит все гейты."""
    return {
        "pnl_delta_pct": pnl,
        "max_drawdown_delta_pct": drawdown,
        "trade_count_delta_pct": trades,
    }


def test_backtest_gates_pass():
    passed, failed = evaluate_backtest_gates(_backtest_result())
    assert passed is True
    assert failed == []


def test_backtest_gates_fail_on_low_pnl():
    # PnL-дельта 1.0 < порога 3.0 -> не проходит, и именно по этому гейту.
    passed, failed = evaluate_backtest_gates(_backtest_result(pnl=1.0))
    assert passed is False
    assert failed == ["pnl_delta_pct>=3"]


def _forward_result(pnl=5.0, expectancy=1.0, drawdown=-1.0, trades=-5.0):
    """Результат forward-теста, который по умолчанию проходит все гейты."""
    return {
        "candidate_pnl_delta_pct": pnl,
        "candidate_expectancy_delta_pct": expectancy,
        "max_drawdown_delta_pct": drawdown,
        "trade_count_delta_pct": trades,
    }


def test_forward_gates_pass():
    passed, failed = evaluate_forward_gates(_forward_result())
    assert passed is True
    assert failed == []


def test_forward_gates_fail_on_negative_expectancy():
    # Отрицательная expectancy-дельта проваливает соответствующий (более строгий) гейт.
    passed, failed = evaluate_forward_gates(_forward_result(expectancy=-0.4))
    assert passed is False
    assert "candidate_expectancy_delta_pct>=0" in failed
