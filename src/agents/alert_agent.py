THRESHOLDS = {
    "temperature": {"low": 5, "high": 45, "unit": "C"},
    "humidity": {"low": 15, "high": 90, "unit": "%"},
    "wind_speed": {"low": None, "high": 20, "unit": "m/s"},
    "rain": {"low": None, "high": 10, "unit": "mm"},
    "aqi": {"low": None, "high": 150, "unit": ""},
    "uvi": {"low": None, "high": 8, "unit": ""},
}

AQI_LEVELS = {
    (0, 50): "Good",
    (51, 100): "Moderate",
    (101, 150): "Unhealthy for Sensitive Groups",
    (151, 200): "Unhealthy",
    (201, 300): "Very Unhealthy",
    (301, 500): "Hazardous",
}


def get_aqi_level(aqi_value):
    for (low, high), label in AQI_LEVELS.items():
        if low <= aqi_value <= high:
            return label
    return "Beyond Index"


def check_alerts(forecast):
    alerts = []

    for metric, limits in THRESHOLDS.items():
        value = forecast.get(metric)
        if value is None:
            continue

        if limits["high"] is not None and value >= limits["high"]:
            alerts.append({
                "metric": metric,
                "value": value,
                "threshold": limits["high"],
                "type": "high",
                "severity": "warning",
                "message": f"{metric.replace('_', ' ').title()} is {value}{limits['unit']} "
                           f"(threshold: {limits['high']}{limits['unit']})",
            })

        if limits["low"] is not None and value <= limits["low"]:
            alerts.append({
                "metric": metric,
                "value": value,
                "threshold": limits["low"],
                "type": "low",
                "severity": "warning",
                "message": f"{metric.replace('_', ' ').title()} is {value}{limits['unit']} "
                           f"(threshold: {limits['low']}{limits['unit']})",
            })

    aqi_value = forecast.get("aqi")
    if aqi_value is not None:
        aqi_level = get_aqi_level(aqi_value)
        if aqi_value > 200:
            alerts.append({
                "metric": "aqi",
                "value": aqi_value,
                "threshold": 200,
                "type": "critical",
                "severity": "critical",
                "message": f"AQI is {aqi_value} ({aqi_level}) - HAZARDOUS conditions",
            })

    uvi_value = forecast.get("uvi")
    if uvi_value is not None and uvi_value >= 11:
        alerts.append({
            "metric": "uvi",
            "value": uvi_value,
            "threshold": 11,
            "type": "critical",
            "severity": "critical",
            "message": f"UV Index is {uvi_value} - EXTREME risk of harm",
        })

    return alerts


def alert_agent_node(state):
    forecast = state.get("forecast", {})
    alerts = check_alerts(forecast)

    state["alerts"] = alerts
    if alerts:
        alert_summary = f"{len(alerts)} alert(s): " + "; ".join(a["message"] for a in alerts)
    else:
        alert_summary = "No alerts - all metrics within safe ranges"

    state["messages"].append({
        "role": "alert_agent",
        "content": alert_summary,
    })

    return state


if __name__ == "__main__":
    from src.agents.forecast_agent import generate_forecast

    forecast = generate_forecast()
    print("Forecast:")
    for k, v in forecast.items():
        if k != "timestamp":
            print(f"  {k}: {v}")

    alerts = check_alerts(forecast)
    print(f"\nAlerts ({len(alerts)}):")
    if alerts:
        for a in alerts:
            print(f"  [{a['severity'].upper()}] {a['message']}")
    else:
        print("  No alerts")