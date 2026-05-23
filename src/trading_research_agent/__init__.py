"""Trading Research Agent — небольшой учебный каркас на LangGraph.

Публичные хелперы для удобства:

    from trading_research_agent import build_graph, build_initial_state
"""

from .graph import build_graph
from .state import build_initial_state

__all__ = ["build_graph", "build_initial_state"]
__version__ = "0.1.0"
