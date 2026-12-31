from langgraph.graph import StateGraph, END
from typing import TypedDict


class AgentState(TypedDict):
    messages: list
    forecast: dict
    alerts: list
    weather_report: str
    data_drift: dict
    model_drift: dict
    retrain_triggered: bool


def create_initial_state():
    return AgentState(
        messages=[],
        forecast={},
        alerts=[],
        weather_report="",
        data_drift={},
        model_drift={},
        retrain_triggered=False,
    )


def build_graph():
    from src.agents.forecast_agent import forecast_agent_node
    from src.agents.alert_agent import alert_agent_node
    from src.agents.weather_report_agent import weather_report_node
    from src.agents.drift_agent import drift_agent_node

    graph = StateGraph(AgentState)

    graph.add_node("forecast_node", forecast_agent_node)
    graph.add_node("alert_node", alert_agent_node)
    graph.add_node("report_node", weather_report_node)
    graph.add_node("drift_node", drift_agent_node)

    graph.set_entry_point("forecast_node")
    graph.add_edge("forecast_node", "alert_node")
    graph.add_edge("alert_node", "report_node")
    graph.add_edge("report_node", "drift_node")
    graph.add_edge("drift_node", END)

    return graph.compile()


def run_agents():
    print("Building agent graph...")
    app = build_graph()

    print("Running all agents...\n")
    initial_state = create_initial_state()
    result = app.invoke(initial_state)

    print("=" * 60)
    print("AGENT PIPELINE RESULTS")
    print("=" * 60)

    print("\n1. FORECAST:")
    for k, v in result["forecast"].items():
        if k != "timestamp":
            print(f"   {k}: {v}")

    print(f"\n2. ALERTS ({len(result['alerts'])}):")
    if result["alerts"]:
        for a in result["alerts"]:
            print(f"   [{a['severity'].upper()}] {a['message']}")
    else:
        print("   No alerts")

    print(f"\n3. WEATHER REPORT:")
    print(f"   {result['weather_report']}")

    drifted = [k for k, v in result["data_drift"].items() if v["drifted"]]
    retrain = [k for k, v in result["model_drift"].items() if v["needs_retrain"]]
    print(f"\n4. DRIFT:")
    print(f"   Data drift: {len(drifted)} features drifted")
    print(f"   Model drift: {len(retrain)} models need retraining")
    print(f"   Retrain triggered: {result['retrain_triggered']}")

    print("\n" + "=" * 60)
    print("AGENT MESSAGE LOG:")
    for msg in result["messages"]:
        print(f"  [{msg['role']}] {msg['content'][:100]}")

    return result


if __name__ == "__main__":
    run_agents()