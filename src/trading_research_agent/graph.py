"""Сборка и компиляция конечного автомата (state machine) на LangGraph.

Напоминание: граф в LangGraph — это
State + узлы + рёбра. Обычные рёбра фиксированы («всегда A -> B»); *условное*
ребро запускает маленькую функцию-роутер, которая смотрит на State и решает,
какой узел следующий. Мы используем одно условное ребро после
``evaluate_backtest_batch``, чтобы реализовать ветвление: цикл повтора / forward-
тест / отказ.

Форма графа:

    START
      -> load_period_data -> build_evidence_pack -> retrieve_research_memory
      -> generate_hypothesis_batch -> deduplicate_against_memory
      -> run_backtest_batch -> evaluate_backtest_batch
           |-- есть победители ----------> run_forward_test_simulation
           |-- нет победителей + попытки -> reflect_on_backtest_failures -> generate_hypothesis_batch
           |-- нет победителей + бюджет 0 -> generate_final_report
    run_forward_test_simulation -> evaluate_forward_results -> generate_final_report -> END
"""

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ResearchState


def route_after_backtest(state: ResearchState) -> str:
    """Условное ребро: решить, что делать после оценки набора бэктеста."""
    if state["backtest_winners"]:
        return "run_forward_test_simulation"

    attempts_left = state["generation_attempt"] < state["max_generation_attempts"]
    budget_left = state["backtest_runs_used"] < state["max_backtest_runs"]
    if attempts_left and budget_left:
        return "reflect_on_backtest_failures"

    # Нет победителей и не осталось бюджета/попыток -> остановиться и отчитаться.
    return "generate_final_report"


def build_graph():
    """Связать все узлы и рёбра, затем скомпилировать граф."""
    builder = StateGraph(ResearchState)

    # 1) Регистрируем узлы (имя -> функция).
    builder.add_node("load_period_data", nodes.load_period_data)
    builder.add_node("build_evidence_pack", nodes.build_evidence_pack)
    builder.add_node("retrieve_research_memory", nodes.retrieve_research_memory)
    builder.add_node("generate_hypothesis_batch", nodes.generate_hypothesis_batch)
    builder.add_node("deduplicate_against_memory", nodes.deduplicate_against_memory)
    builder.add_node("run_backtest_batch", nodes.run_backtest_batch)
    builder.add_node("evaluate_backtest_batch", nodes.evaluate_backtest_batch)
    builder.add_node("reflect_on_backtest_failures", nodes.reflect_on_backtest_failures)
    builder.add_node("run_forward_test_simulation", nodes.run_forward_test_simulation)
    builder.add_node("evaluate_forward_results", nodes.evaluate_forward_results)
    builder.add_node("generate_final_report", nodes.generate_final_report)

    # 2) Линейные рёбра до первой точки принятия решения.
    builder.add_edge(START, "load_period_data")
    builder.add_edge("load_period_data", "build_evidence_pack")
    builder.add_edge("build_evidence_pack", "retrieve_research_memory")
    builder.add_edge("retrieve_research_memory", "generate_hypothesis_batch")
    builder.add_edge("generate_hypothesis_batch", "deduplicate_against_memory")
    builder.add_edge("deduplicate_against_memory", "run_backtest_batch")
    builder.add_edge("run_backtest_batch", "evaluate_backtest_batch")

    # 3) Условное ребро: трёхсторонняя развилка после оценки бэктеста.
    builder.add_conditional_edges(
        "evaluate_backtest_batch",
        route_after_backtest,
        {
            "run_forward_test_simulation": "run_forward_test_simulation",
            "reflect_on_backtest_failures": "reflect_on_backtest_failures",
            "generate_final_report": "generate_final_report",
        },
    )

    # 4) Цикл повтора: разбор провалов ведёт к новой попытке генерации.
    builder.add_edge("reflect_on_backtest_failures", "generate_hypothesis_batch")

    # 5) Путь успеха: forward-тест -> оценка -> отчёт.
    builder.add_edge("run_forward_test_simulation", "evaluate_forward_results")
    builder.add_edge("evaluate_forward_results", "generate_final_report")
    builder.add_edge("generate_final_report", END)

    return builder.compile()
