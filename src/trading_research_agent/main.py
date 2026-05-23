"""Точка входа CLI: собрать граф, запустить на dummy-данных, напечатать сводку.

Запуск:

    python -m trading_research_agent.main

(Разовую настройку, которая кладёт пакет на путь импорта, см. в README.)
"""

from .graph import build_graph
from .state import build_initial_state


def main() -> None:
    graph = build_graph()
    final_state = graph.invoke(build_initial_state())

    # Печатаем короткую человекочитаемую сводку прогона.
    print("\n=== Trading Research Agent — run complete ===")
    print(f"Bot:               {final_state['bot_id']} / {final_state['strategy_name']}")
    print(f"Period:            {final_state['period_start']} → {final_state['period_end']}")
    print(f"Status:            {final_state['status']}")
    print(f"Stop reason:       {final_state['stop_reason']}")
    print(f"Generation attempts: {final_state['generation_attempt']}")
    print(f"Backtest runs used:  {final_state['backtest_runs_used']}")
    print(f"Backtest winners:  {[hypothesis['hypothesis_id'] for hypothesis in final_state['backtest_winners']]}")
    print(f"Forward winners:   {[hypothesis['hypothesis_id'] for hypothesis in final_state['forward_winners']]}")
    print(f"Report written to: {final_state['report_path']}")
    print("=============================================\n")


if __name__ == "__main__":
    main()
