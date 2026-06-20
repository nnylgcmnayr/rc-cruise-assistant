"""
Open-Meteo API client for current port weather conditions.

Isolated here so tools.py stays focused on Gemini declarations and dispatch —
adding a new external data source means adding a new module like this one,
not growing tools.py into a multi-API file.
"""

import requests

# WMO weather code descriptions (subset covering typical coastal/port conditions)
WEATHER_DESCRIPTIONS: dict[int, str] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Icy fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Heavy drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Light rain showers", 81: "Moderate rain showers", 82: "Heavy rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail",
}


def get_port_weather(city: str) -> dict:
    """
    Fetch current weather conditions for a cruise port city using Open-Meteo.

    Two-step call: geocode the city name to lat/lon, then retrieve current
    conditions. Returns a plain dict so Gemini can read and summarize the data.
    On any network failure, returns an error key instead of raising — the model
    handles graceful degradation in its response.
    """
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=8,
        )
        geo.raise_for_status()
        results = geo.json().get("results")
        if not results:
            return {"error": f"Could not find location: {city!r}"}

        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        location_name = f"{loc.get('name')}, {loc.get('country', '')}"

        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,weather_code,wind_speed_10m,relative_humidity_2m",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "timezone": "auto",
            },
            timeout=8,
        )
        weather.raise_for_status()
        current = weather.json().get("current", {})

        return {
            "location": location_name,
            "temperature_f": current.get("temperature_2m"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "wind_speed_mph": current.get("wind_speed_10m"),
            "conditions": WEATHER_DESCRIPTIONS.get(current.get("weather_code", -1), "Unknown"),
        }

    except requests.RequestException as e:
        return {"error": f"Weather service unavailable: {e}"}
