"""
Gemini tool declarations and dispatch table for the Royal Caribbean Cruise Planning Assistant.

Each external data source lives in its own module (e.g. weather.py). This file
registers those functions with Gemini and maps their names to callables so the
dispatch loop in assistant.py can invoke whichever tool the model requests.

To add a new tool: implement it in its own module, import it here, add it to
TOOL_FUNCTIONS, add a FunctionDeclaration to the relevant Tool object, and
add that Tool to ALL_TOOLS. No changes required to assistant.py.
"""

from google.genai import types
from weather import get_port_weather

# Maps function name → callable — used by the dispatch loop in assistant.py.
# The key must match the name field in the corresponding FunctionDeclaration.
TOOL_FUNCTIONS: dict[str, callable] = {
    "get_port_weather": get_port_weather,
}

WEATHER_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_port_weather",
            description=(
                "Get current real-time weather conditions at a cruise port or destination city. "
                "Only call this when the user asks about RIGHT NOW or TODAY's weather at a specific location. "
                "Do NOT call this for historical weather (past days or weeks), seasonal averages, or general climate questions — "
                "this tool cannot retrieve past data, only live current conditions."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "city": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "The port or city name to look up "
                            "(e.g. 'Cozumel', 'Nassau', 'Barcelona', 'Juneau', 'St. Maarten')"
                        ),
                    ),
                },
                required=["city"],
            ),
        )
    ]
)

# Single import point for all tools — add new Tool objects here so assistant.py
# never needs to change when tools are added.
ALL_TOOLS = [WEATHER_TOOL]
