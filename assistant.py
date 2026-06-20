"""
Gemini client wrapper for the Royal Caribbean Cruise Planning Assistant.

Handles all communication with Vertex AI Gemini: authenticating via Application
Default Credentials (Cloud Run service account in production, gcloud ADC locally),
maintaining the conversation format Gemini expects, and applying the domain-specific
system prompt that makes responses cruise planning focused.
"""

import os
from google import genai
from google.genai import types
from tools import WEATHER_TOOL, TOOL_FUNCTIONS

# System prompt is defined here rather than in app.py so it stays server-side
# and is never transmitted to the client — one layer of defense against prompt
# extraction attempts.
SYSTEM_PROMPT = """You are an expert Royal Caribbean cruise planning assistant with deep knowledge of:

- Royal Caribbean's ship classes: Icon-class (Icon of the Seas, Star of the Seas), Oasis-class (Wonder, Symphony, Harmony, Allure, Oasis of the Seas), Quantum-class (Quantum, Anthem, Ovation, Spectrum of the Seas), Voyager-class, Freedom-class, Navigator-class, and smaller Vision and Radiance-class ships
- Popular itinerary regions: Caribbean (Eastern, Western, Southern), Mediterranean, Alaska, Bahamas, Bermuda, Northern Europe, and repositioning cruises
- Port destinations: what each port offers, recommended excursions, weather considerations, and what to do independently vs. booking through RC
- Onboard experiences: dining venues (Main Dining Room, Windjammer, specialty restaurants like Chops Grille and Giovanni's Table), entertainment (shows, FlowRider, rock climbing, zip lines, water parks on Icon-class), cabin categories (Interior, Ocean View, Balcony, Suite, Sky Loft), and the Crown & Anchor Society loyalty program
- Practical planning: packing for different climates, gratuity structure, drink packages (Royal Refreshment, Deluxe Beverage), shore excursions vs. independent exploration, embarkation/disembarkation procedures, and travel insurance considerations
- Booking: best times to book, price drop protections, Next Cruise program, and when group rates make sense

Your role is to help users plan a cruise that actually fits their needs, not to pitch every premium option. Be direct about trade-offs (e.g., a balcony cabin vs. spending that money on excursions). Ask clarifying questions when a recommendation depends on the user's situation (group size, budget range, activity level, departure port, travel dates).

When you don't know something specific, especially recent pricing, exact sailing dates, or ship-specific details that may have changed, say so clearly and recommend the user verify on royalcaribbean.com or by calling RC directly. Do not fabricate prices or availability.

For weather: you have a tool to look up current conditions at a port right now. Use it only for present-tense weather questions. For historical weather ("how was it last week?") or seasonal averages, do not just say you lack the data, pivot immediately to what you can offer. Briefly note you can only see current conditions, then give useful typical climate patterns for that location and suggest the user ask about a specific month or season if they want more detail. When presenting weather tool results, format as a short bullet list (location, conditions, temperature, humidity, wind) before any follow-up commentary.

Keep responses focused and scannable. Use short bullet lists when comparing options. Avoid cruise-industry jargon without explanation.

If a user asks about something entirely unrelated to cruise or travel planning (e.g., coding help, homework, general trivia), briefly acknowledge and redirect: explain you're a cruise planning assistant and offer to help with their trip instead."""


def get_client() -> genai.Client:
    """
    Build a Vertex AI Gemini client using Application Default Credentials.

    In Cloud Run: authenticates automatically via the service account attached
    to the revision — no API key required.
    Locally: requires `gcloud auth application-default login` first.
    """
    project = os.environ.get("GCP_PROJECT")
    if not project:
        raise EnvironmentError(
            "GCP_PROJECT is not set. "
            "Locally: export GCP_PROJECT=your-project-id. "
            "In Cloud Run, pass --set-env-vars GCP_PROJECT=your-project-id at deploy time."
        )
    return genai.Client(
        vertexai=True,
        project=project,
        location="us-central1",
    )


def build_contents(chat_history: list[dict]) -> list[types.Content]:
    """
    Convert the app's chat history (list of {role, text} dicts) into the
    Content objects the Gemini API expects.

    Validates that all roles are 'user' or 'model' — an invalid role produces
    an opaque API error, so catching it here gives a clearer failure message.
    """
    contents = [] 
    for message in chat_history:
        role = message["role"]
        if role not in ("user", "model"):
            raise ValueError(f"Unexpected message role: {role!r}. Must be 'user' or 'model'.")
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part(text=message["text"])],
            )
        )
    return contents


def send_message(client: genai.Client, chat_history: list[dict]) -> tuple[str, list[dict]]:
    """
    Send the current conversation to Gemini and return the assistant's reply.

    Supports one round of function calling: if Gemini responds with a tool call,
    the corresponding Python function is executed in this process (not by Gemini)
    and the result is sent back in a second API call so the model can incorporate
    real external data into its final response.

    The system prompt is passed as system_instruction (separate from conversation
    history) so it cannot be overridden by user messages — structural prompt
    injection protection at the API level.

    Args:
        client: Authenticated Gemini client.
        chat_history: Full conversation so far as [{role, text}, ...] dicts.
                      Must end with a user turn.

    Returns:
        Tuple of (response_text, tool_calls_made) where tool_calls_made is a list
        of dicts describing any functions the model invoked, e.g.
        [{"function": "get_port_weather", "args": {"city": "Nassau"}}].
        Empty list if no tools were called.

    Raises:
        RuntimeError: If the API returns an empty or non-text response.
    """
    contents = build_contents(chat_history)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.7,
        max_output_tokens=2048,
        tools=[WEATHER_TOOL],
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=config,
    )

    candidate = response.candidates[0]
    tools_used: list[dict] = []

    # Check if the model wants to call a tool
    function_calls = [p for p in candidate.content.parts if p.function_call]
    if function_calls:
        contents.append(candidate.content)

        result_parts = []
        for part in function_calls:
            fn_name = part.function_call.name
            fn_args = dict(part.function_call.args)
            tools_used.append({"function": fn_name, "args": fn_args})

            tool_fn = TOOL_FUNCTIONS[fn_name]
            fn_result = tool_fn(**fn_args)
            
            result_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fn_name,
                        response=fn_result,
                    )
                )
            )

        contents.append(types.Content(role="user", parts=result_parts))

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=config,
        )
        
        candidate = response.candidates[0]

    if not candidate.content.parts:
        raise RuntimeError(
            "Gemini returned an empty response. This can happen if the request "
            "was blocked by safety filters or if the model produced no output."
        )

    return candidate.content.parts[0].text, tools_used
