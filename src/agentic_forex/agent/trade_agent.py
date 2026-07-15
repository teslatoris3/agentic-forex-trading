"""High-level entry point: pick the LLM tool-calling loop if a key is
configured, otherwise fall back to the deterministic rule-based agent."""
from __future__ import annotations

from dataclasses import dataclass

from agentic_forex.config import settings
from agentic_forex.knowledge_graph.kag_retriever import KagRetriever
from agentic_forex.knowledge_graph.neo4j_client import Neo4jClient
from agentic_forex.rag.retriever import RagRetriever
from agentic_forex.tools.registry import ToolBox


@dataclass
class TradeThesis:
    pair: str
    thesis: str
    used_llm: bool


class TradeAgent:
    def __init__(self, toolbox: ToolBox | None = None):
        self.toolbox = toolbox if toolbox is not None else build_default_toolbox()

    def analyze(self, pair: str) -> TradeThesis:
        if settings.has_llm:
            from agentic_forex.agent.orchestrator import LlmOrchestrator

            thesis_text = LlmOrchestrator(self.toolbox).analyze(pair)
            return TradeThesis(pair=pair, thesis=thesis_text, used_llm=True)

        from agentic_forex.agent.rule_based import run_rule_based_agent

        thesis_text, _trace = run_rule_based_agent(pair, self.toolbox)
        return TradeThesis(pair=pair, thesis=thesis_text, used_llm=False)


def build_default_toolbox() -> ToolBox:
    """Wires up a ToolBox against whatever is actually reachable: Neo4j and
    the RAG index are optional, and tools degrade gracefully if absent."""
    kag_retriever = None
    try:
        client = Neo4jClient()
        if client.verify_connectivity():
            kag_retriever = KagRetriever(client)
        else:
            client.close()
    except Exception:
        kag_retriever = None

    rag_retriever = None
    try:
        rag_retriever = RagRetriever.from_path()
    except (FileNotFoundError, EOFError):
        rag_retriever = None

    return ToolBox(kag_retriever=kag_retriever, rag_retriever=rag_retriever)
