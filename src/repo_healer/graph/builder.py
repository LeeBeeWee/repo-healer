"""Thin graph: all asynchronous I/O and local model loops live in the nodes."""

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from repo_healer.graph.nodes import Nodes
from repo_healer.graph.runtime import Node
from repo_healer.graph.state import AgentState, Phase


def build_graph(nodes: Nodes, checkpointer: AsyncSqliteSaver):
    flow = StateGraph(AgentState)

    def register(phase: Phase, handler: Node) -> None:
        async def invoke(state: AgentState) -> AgentState:
            return await nodes.rt.execute(state, phase, handler)

        flow.add_node(phase, invoke)

    async def review(state: AgentState) -> AgentState:
        # LangGraph replays this node on resume. Nothing before interrupt may have side effects.
        response = interrupt({"thread_id": state["thread_id"], "patch_diff": state["patch_diff"]})
        state["decision"] = response["decision"]
        state["feedback"] = response["feedback"]
        return await nodes.rt.execute(state, "human_review", nodes.human_review)

    def route(s: AgentState) -> str:
        if s["status"] == "paused":
            return "human_review"
        if s["status"] != "running":
            return END
        match s["phase"]:
            case "locate":
                return (
                    "reproduce" if nodes.cfg.enable_reproduce and not s["reproduced"] else "patch"
                )
            case "reproduce":
                return "patch"
            case "patch":
                return "verify"
            case "human_review":
                return "verify" if s["decision"] == "approve" else "patch"
            case "verify":
                return "reflect"
            case "reflect":
                return "locate" if s["relocate"] else "patch"

    register("locate", nodes.locate)
    register("reproduce", nodes.reproduce)
    register("patch", nodes.patch)
    flow.add_node("human_review", review)
    register("verify", nodes.verify)
    register("reflect", nodes.reflect)
    flow.add_edge(START, "locate")
    for name in ("locate", "reproduce", "patch", "human_review", "verify", "reflect"):
        flow.add_conditional_edges(name, route)
    return flow.compile(checkpointer=checkpointer)
