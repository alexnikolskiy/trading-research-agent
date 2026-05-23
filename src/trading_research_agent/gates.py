"""Детерминированные гейты — правила pass/fail для бэктеста и forward-теста.

Это доменные правила, а не логика графа: их применяют сразу несколько узлов
(`evaluate_backtest_batch`, `reflect_on_backtest_failures`,
`evaluate_forward_results`), поэтому пороги и проверки собраны в одном месте.

Принцип: LLM может предлагать, но прохождение/провал решает детерминированный код.
"""

# Конкретные числа — учебные dummy-пороги.
#   Backtest = быстрый исторический фильтр.  Forward = более строгий paper-гейт.
BACKTEST_GATES = {"pnl_delta_pct": 3.0, "max_drawdown_delta_pct": 5.0, "trade_count_delta_pct": -30.0}
FORWARD_GATES = {
    "candidate_pnl_delta_pct": 2.0,
    "candidate_expectancy_delta_pct": 0.0,
    "max_drawdown_delta_pct": 3.0,
    "trade_count_delta_pct": -30.0,
}


def evaluate_backtest_gates(result: dict) -> tuple[bool, list[str]]:
    """Применить гейты бэктеста к одному dict BacktestResult.

    Возвращает ``(прошёл, список проваленных гейтов)``.
    """
    failed = []
    if result["pnl_delta_pct"] < BACKTEST_GATES["pnl_delta_pct"]:
        failed.append("pnl_delta_pct>=3")
    if result["max_drawdown_delta_pct"] > BACKTEST_GATES["max_drawdown_delta_pct"]:
        failed.append("max_drawdown_delta_pct<=5")
    if result["trade_count_delta_pct"] < BACKTEST_GATES["trade_count_delta_pct"]:
        failed.append("trade_count_delta_pct>=-30")
    return (len(failed) == 0, failed)


def evaluate_forward_gates(result: dict) -> tuple[bool, list[str]]:
    """Применить (более строгие) forward/paper-гейты к одному dict ForwardTestResult.

    Возвращает ``(прошёл, список проваленных гейтов)``.
    """
    failed = []
    if result["candidate_pnl_delta_pct"] < FORWARD_GATES["candidate_pnl_delta_pct"]:
        failed.append("candidate_pnl_delta_pct>=2")
    if result["candidate_expectancy_delta_pct"] < FORWARD_GATES["candidate_expectancy_delta_pct"]:
        failed.append("candidate_expectancy_delta_pct>=0")
    if result["max_drawdown_delta_pct"] > FORWARD_GATES["max_drawdown_delta_pct"]:
        failed.append("max_drawdown_delta_pct<=3")
    if result["trade_count_delta_pct"] < FORWARD_GATES["trade_count_delta_pct"]:
        failed.append("trade_count_delta_pct>=-30")
    return (len(failed) == 0, failed)
