"""Генерация гипотез (детерминированная для MVP).

    >>> LLM HOOK <<<
Сейчас здесь возвращаются написанные руками детерминированные гипотезы на основе
номера попытки и аналитической сводки. В будущей версии замените тело
``propose_hypotheses`` на вызов LLM, который возвращает структурированный вывод
(``list[Hypothesis]``) — остальная часть графа не изменится, потому что всё дальше
уже говорит на схеме Hypothesis.
"""

from .schemas import DSLAction, DSLCondition, Hypothesis, HypothesisDSL


def _make_hypothesis(hid, title, hclass, target, effect, change_type, metric, op, value, params, tags):
    """Маленький хелпер для сборки провалидированной Hypothesis без повторов."""
    return Hypothesis(
        hypothesis_id=hid,
        title=title,
        hypothesis_class=hclass,
        target_problem=target,
        expected_effect=effect,
        dsl=HypothesisDSL(
            change_type=change_type,
            condition=DSLCondition(metric=metric, operator=op, value=value),
            action=DSLAction(type=change_type, params=params),
        ),
        tags=tags,
    )


def propose_hypotheses(evidence_pack: dict, attempt: int, failure_feedback: list[dict]) -> list[Hypothesis]:
    """Вернуть набор из 3 структурированных гипотез.

    Попытка 1 пробует широкие, второстепенные идеи. Если они провалятся, шаг
    разбора провалов фиксирует доминирующий паттерн убытков, и попытка 2 бьёт
    прямо по нему — это и есть поведение «учиться на провале», которое делает
    систему агентом, а не жёстко заданным сценарием.
    """
    if attempt <= 1:
        # Первый набор: правдоподобные, но каждая бьёт лишь по редкому паттерну.
        return [
            _make_hypothesis(
                "H101", "Require OI recovery before re-entry", "entry_filter",
                "entries taken while open interest is still dumping",
                "skip low-quality entries during OI dumps", "skip_entry",
                "oi_recovery", "<", 0.2, {}, ["oi_recovery", "entry_filter"],
            ),
            _make_hypothesis(
                "H102", "Skip entries on weak signal quality", "entry_filter",
                "entries on low-confidence signals", "avoid low-quality entries",
                "skip_entry", "signal_quality", "<", 0.3, {}, ["signal_quality", "entry_filter"],
            ),
            _make_hypothesis(
                "H103", "Reduce DCA when rebound is already strong", "dca_control",
                "over-scaling into already-strong rebounds", "reduce wasted DCA legs",
                "reduce_dca", "rebound_strength", ">", 0.85, {"max_dca": 1},
                ["dca_control", "strong_rebound"],
            ),
        ]

    # Второй набор: подсказан разбором провалов -> бьём по доминирующему паттерну убытков
    # (входы на слабом отскоке, в которые потом тяжело усреднялись в минус).
    return [
        _make_hypothesis(
            "H201", "Delay entry after a weak bounce", "entry_delay",
            "failed rebound entries after a weak bounce",
            "reduce losing trades that entered on a weak bounce", "delay_entry",
            "close_drift_3", "<", -1.0, {"bars": 2}, ["entry_delay", "weak_bounce"],
        ),
        _make_hypothesis(
            "H202", "Cap DCA on heavily scaled losers", "dca_control",
            "heavy DCA into weak-bounce trades", "limit scale-ins on weak setups",
            "reduce_dca", "scale_in_count", ">=", 2.0, {"max_dca": 1},
            ["dca_control", "weak_bounce"],
        ),
        _make_hypothesis(
            "H203", "Fail-fast exit on weak post-entry drift", "exit_rule",
            "trades that keep drifting against us after entry",
            "cut losers earlier after a weak post-entry drift", "fail_fast_exit",
            "post_entry_drift", "<", -0.5, {"max_adverse_bars": 3}, ["exit_rule", "weak_bounce"],
        ),
    ]
