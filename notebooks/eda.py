import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

df = pd.read_parquet("data/processed/features_historical.parquet")
print(f"Dataset shape: {df.shape}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

os.makedirs("reports/figures", exist_ok=True)

print(f"\nRows: {len(df)}")
print(f"Columns: {len(df.columns)}")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values!")

core_cols = ["temperature_c", "humidity_pct", "wind_speed_ms", "rain_1h_mm", "aqi", "uvi"]
print(df[core_cols].describe().round(2).to_string())

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Temperature Analysis - Karachi", fontsize=16, fontweight="bold")

axes[0, 0].plot(df["timestamp"], df["temperature_c"], color="#e74c3c", linewidth=0.5)
axes[0, 0].set_title("Temperature Over Time")
axes[0, 0].set_ylabel("Temperature (°C)")

axes[0, 1].hist(df["temperature_c"], bins=40, color="#e74c3c", edgecolor="black", alpha=0.7)
axes[0, 1].set_title("Temperature Distribution")
axes[0, 1].set_xlabel("Temperature (°C)")

hourly_temp = df.groupby("hour")["temperature_c"].mean()
axes[1, 0].bar(hourly_temp.index, hourly_temp.values, color="#e74c3c", alpha=0.7)
axes[1, 0].set_title("Average Temperature by Hour")
axes[1, 0].set_xlabel("Hour of Day")
axes[1, 0].set_ylabel("Temperature (°C)")

axes[1, 1].boxplot([df[df["hour"] == h]["temperature_c"].values for h in range(0, 24, 4)],
                    labels=[f"{h}:00" for h in range(0, 24, 4)])
axes[1, 1].set_title("Temperature by Time of Day")
axes[1, 1].set_ylabel("Temperature (°C)")

plt.tight_layout()
plt.savefig("reports/figures/eda_temperature.png", dpi=150)
plt.close()
print("\nSaved: reports/figures/eda_temperature.png")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Humidity Analysis - Karachi", fontsize=16, fontweight="bold")

axes[0, 0].plot(df["timestamp"], df["humidity_pct"], color="#3498db", linewidth=0.5)
axes[0, 0].set_title("Humidity Over Time")
axes[0, 0].set_ylabel("Humidity (%)")

axes[0, 1].hist(df["humidity_pct"], bins=40, color="#3498db", edgecolor="black", alpha=0.7)
axes[0, 1].set_title("Humidity Distribution")
axes[0, 1].set_xlabel("Humidity (%)")

hourly_hum = df.groupby("hour")["humidity_pct"].mean()
axes[1, 0].bar(hourly_hum.index, hourly_hum.values, color="#3498db", alpha=0.7)
axes[1, 0].set_title("Average Humidity by Hour")
axes[1, 0].set_xlabel("Hour of Day")
axes[1, 0].set_ylabel("Humidity (%)")

axes[1, 1].scatter(df["temperature_c"], df["humidity_pct"], alpha=0.3, s=5, color="#3498db")
axes[1, 1].set_title("Temperature vs Humidity")
axes[1, 1].set_xlabel("Temperature (°C)")
axes[1, 1].set_ylabel("Humidity (%)")

plt.tight_layout()
plt.savefig("reports/figures/eda_humidity.png", dpi=150)
plt.close()
print("Saved: reports/figures/eda_humidity.png")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Air Quality Index Analysis - Karachi", fontsize=16, fontweight="bold")

axes[0, 0].plot(df["timestamp"], df["aqi"], color="#e67e22", linewidth=0.5)
axes[0, 0].axhline(y=100, color="green", linestyle="--", label="Moderate")
axes[0, 0].axhline(y=150, color="red", linestyle="--", label="Unhealthy")
axes[0, 0].legend()
axes[0, 0].set_title("AQI Over Time")
axes[0, 0].set_ylabel("AQI")

axes[0, 1].hist(df["aqi"], bins=40, color="#e67e22", edgecolor="black", alpha=0.7)
axes[0, 1].set_title("AQI Distribution")
axes[0, 1].set_xlabel("AQI")

hourly_aqi = df.groupby("hour")["aqi"].mean()
axes[1, 0].bar(hourly_aqi.index, hourly_aqi.values, color="#e67e22", alpha=0.7)
axes[1, 0].set_title("Average AQI by Hour")
axes[1, 0].set_xlabel("Hour of Day")
axes[1, 0].set_ylabel("AQI")

pollutants = ["pm25", "pm10", "o3", "no2", "so2", "co"]
pollutant_means = [df[p].mean() for p in pollutants]
axes[1, 1].barh(pollutants, pollutant_means, color=["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12", "#1abc9c"])
axes[1, 1].set_title("Average Pollutant Levels")
axes[1, 1].set_xlabel("Concentration")

plt.tight_layout()
plt.savefig("reports/figures/eda_aqi.png", dpi=150)
plt.close()
print("Saved: reports/figures/eda_aqi.png")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Wind Analysis - Karachi", fontsize=16, fontweight="bold")

axes[0].plot(df["timestamp"], df["wind_speed_ms"], color="#2ecc71", linewidth=0.5)
axes[0].set_title("Wind Speed Over Time")
axes[0].set_ylabel("Wind Speed (m/s)")

axes[1].hist(df["wind_speed_ms"], bins=40, color="#2ecc71", edgecolor="black", alpha=0.7)
axes[1].set_title("Wind Speed Distribution")
axes[1].set_xlabel("Wind Speed (m/s)")

hourly_wind = df.groupby("hour")["wind_speed_ms"].mean()
axes[2].bar(hourly_wind.index, hourly_wind.values, color="#2ecc71", alpha=0.7)
axes[2].set_title("Average Wind Speed by Hour")
axes[2].set_xlabel("Hour of Day")
axes[2].set_ylabel("Wind Speed (m/s)")

plt.tight_layout()
plt.savefig("reports/figures/eda_wind.png", dpi=150)
plt.close()
print("Saved: reports/figures/eda_wind.png")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Precipitation Analysis - Karachi", fontsize=16, fontweight="bold")

axes[0].bar(df["timestamp"], df["rain_1h_mm"], color="#3498db", width=0.04)
axes[0].set_title("Rainfall Over Time")
axes[0].set_ylabel("Rain (mm/h)")

rain_hours = df[df["rain_1h_mm"] > 0]
no_rain = len(df) - len(rain_hours)
axes[1].pie([no_rain, len(rain_hours)], labels=["No Rain", "Rain"],
            colors=["#ecf0f1", "#3498db"], autopct="%1.1f%%", startangle=90)
axes[1].set_title(f"Rain Frequency ({len(rain_hours)} of {len(df)} hours)")

if len(rain_hours) > 0:
    axes[2].hist(rain_hours["rain_1h_mm"], bins=20, color="#3498db", edgecolor="black", alpha=0.7)
    axes[2].set_title("Rainfall Distribution (rainy hours only)")
    axes[2].set_xlabel("Rain (mm/h)")
else:
    axes[2].text(0.5, 0.5, "No rainfall recorded", ha="center", va="center")
    axes[2].set_title("Rainfall Distribution")

plt.tight_layout()
plt.savefig("reports/figures/eda_precipitation.png", dpi=150)
plt.close()
print("Saved: reports/figures/eda_precipitation.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("UV Index Analysis - Karachi", fontsize=16, fontweight="bold")

axes[0].plot(df["timestamp"], df["uvi"], color="#f39c12", linewidth=0.5)
axes[0].set_title("UV Index Over Time")
axes[0].set_ylabel("UV Index")

hourly_uvi = df.groupby("hour")["uvi"].mean()
axes[1].bar(hourly_uvi.index, hourly_uvi.values, color="#f39c12", alpha=0.7)
axes[1].set_title("Average UV Index by Hour")
axes[1].set_xlabel("Hour of Day")
axes[1].set_ylabel("UV Index")

plt.tight_layout()
plt.savefig("reports/figures/eda_uvi.png", dpi=150)
plt.close()
print("Saved: reports/figures/eda_uvi.png")

fig, ax = plt.subplots(figsize=(12, 10))
corr_cols = ["temperature_c", "humidity_pct", "pressure_hpa", "wind_speed_ms",
             "clouds_pct", "rain_1h_mm", "uvi", "aqi", "pm25", "pm10", "o3", "no2", "co"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/eda_correlation.png", dpi=150)
plt.close()
print("Saved: reports/figures/eda_correlation.png")

print(f"\nAll figures saved to reports/figures/")
print(f"Total plots generated: 7")
rain_hours = df[df["rain_1h_mm"] > 0]
print(f"\nKey findings:")
print(f"  Temperature range: {df['temperature_c'].min():.1f} to {df['temperature_c'].max():.1f} C")
print(f"  Average AQI: {df['aqi'].mean():.0f}")
print(f"  Rainy hours: {len(rain_hours)} out of {len(df)} ({100*len(rain_hours)/len(df):.1f}%)")
print(f"  Max UV Index: {df['uvi'].max():.1f}")
print(f"  Dominant pollutant: PM2.5 ({(df['dominant_pollutant']=='pm25').mean()*100:.0f}% of time)")