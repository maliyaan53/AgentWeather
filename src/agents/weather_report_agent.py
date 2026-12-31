import os
from groq import Groq
from src.feature_pipeline.config import GROQ_API_KEY


def generate_report_with_llm(forecast, alerts):
    client = Groq(api_key=GROQ_API_KEY)

    alert_text = ""
    if alerts:
        alert_text = "\nActive Alerts:\n"
        for a in alerts:
            alert_text += f"- [{a['severity'].upper()}] {a['message']}\n"
    else:
        alert_text = "\nNo active alerts."

    prompt = (
        f"You are a weather reporter for Karachi, Pakistan. "
        f"Write a short, clear weather report (3-4 sentences) based on this 24-hour forecast:\n\n"
        f"Temperature: {forecast.get('temperature', 'N/A')} C\n"
        f"Humidity: {forecast.get('humidity', 'N/A')}%\n"
        f"Wind Speed: {forecast.get('wind_speed', 'N/A')} m/s\n"
        f"Rain: {forecast.get('rain', 'N/A')} mm\n"
        f"AQI: {forecast.get('aqi', 'N/A')}\n"
        f"UV Index: {forecast.get('uvi', 'N/A')}\n"
        f"{alert_text}\n"
        f"Keep it professional and mention any health advisories if AQI is high."
    )

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=300,
        )
        report = response.choices[0].message.content
        return report
    except Exception as e:
        return generate_fallback_report(forecast, alerts)


def generate_fallback_report(forecast, alerts):
    temp = forecast.get("temperature", "N/A")
    humidity = forecast.get("humidity", "N/A")
    wind = forecast.get("wind_speed", "N/A")
    rain = forecast.get("rain", "N/A")
    aqi = forecast.get("aqi", "N/A")
    uvi = forecast.get("uvi", "N/A")

    report = (
        f"Karachi Weather Forecast (Next 24 Hours): "
        f"Temperature expected at {temp}C with {humidity}% humidity. "
        f"Winds at {wind} m/s with {rain}mm rainfall expected. "
        f"Air Quality Index at {aqi}. UV Index at {uvi}."
    )

    if alerts:
        report += " ALERTS: "
        for a in alerts:
            report += f"{a['message']}. "

    return report


def weather_report_node(state):
    forecast = state.get("forecast", {})
    alerts = state.get("alerts", [])

    report = generate_report_with_llm(forecast, alerts)
    state["weather_report"] = report
    state["messages"].append({
        "role": "weather_report_agent",
        "content": report,
    })

    return state


if __name__ == "__main__":
    from src.agents.forecast_agent import generate_forecast
    from src.agents.alert_agent import check_alerts

    forecast = generate_forecast()
    alerts = check_alerts(forecast)

    print("Generating weather report...\n")
    report = generate_report_with_llm(forecast, alerts)
    print(report)