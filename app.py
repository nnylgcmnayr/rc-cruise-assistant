"""
Royal Caribbean Cruise Planning Assistant with Streamlit frontend.

Maintains conversation state across Streamlit reruns using session_state,
then forwards the full history to the Gemini client on each user message so
the model has context from the entire session.
"""

import hmac
import os

import streamlit as st
from assistant import get_client, send_message

# Page config

st.set_page_config(
    page_title="Royal Caribbean Cruise Planner",
    page_icon="🚢",
    layout="centered",
)


def require_passcode() -> None:
    """
    Block the app behind a shared demo passcode read from APP_PASSCODE.

    The Cloud Run URL is public, and every chat message is a billed Vertex AI
    call, so the gate keeps bots and link-crawlers from spending the budget.
    This is deliberately lightweight — it's a speed bump for a portfolio demo,
    not real user authentication (no per-user accounts, and the code can be
    shared onward).
    """
    expected = os.environ.get("APP_PASSCODE")
    if not expected:
        # Fail closed: a missing passcode most likely means a misconfigured
        # deploy, and silently running ungated would defeat the point.
        st.error("APP_PASSCODE is not set. Set it locally or via --set-env-vars at deploy time.")
        st.stop()

    if st.session_state.get("unlocked"):
        return

    st.title("🚢 Royal Caribbean Cruise Planner")
    st.write("This is a portfolio demo. Enter the access code to continue.")
    with st.form("passcode_form"):
        attempt = st.text_input("Access code", type="password")
        submitted = st.form_submit_button("Enter")

    # compare_digest avoids leaking how many leading characters matched
    # through response timing, which a plain == comparison can.
    if submitted and hmac.compare_digest(attempt.encode(), expected.encode()):
        st.session_state.unlocked = True
        st.rerun()
    elif submitted:
        st.error("Incorrect access code.")
    st.stop()


# Gate runs before the Gemini client is built so locked-out visitors never
# trigger credential lookups or model calls.
require_passcode()

# Session state initialization

# chat_history holds the conversation as {role, text} dicts. This persists
# across Streamlit reruns within the same browser session.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Initialize the Gemini client once per session to avoid re-authenticating
# on every rerun. Errors here (missing API key) are caught and shown to the user.
if "gemini_client" not in st.session_state:
    try:
        st.session_state.gemini_client = get_client()
    except EnvironmentError as e:
        st.error(str(e))
        st.stop()

# Header 
st.title("🚢 Royal Caribbean Cruise Planner")
st.caption(
    "AI-powered cruise planning assistant. Ask about itineraries, ships, ports, "
    "dining, excursions, packing, or anything else cruise-related."
)
st.divider()

# Render conversation history
for message in st.session_state.chat_history:
    display_role = "user" if message["role"] == "user" else "assistant"
    with st.chat_message(display_role):
        st.markdown(message["text"])

# Handle new user input
user_input = st.chat_input("Ask about cruises, itineraries, ships, ports…")

if user_input:
    # Immediately display the user's message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "text": user_input})

    # Call Gemini with the full conversation history
    with st.chat_message("assistant"):
        with st.spinner("Planning…"):
            try:
                reply, tools_used = send_message(
                    st.session_state.gemini_client,
                    st.session_state.chat_history,
                )
                if tools_used:
                    # Helpful to live demo to prove tool usage
                    for call in tools_used:
                        st.caption(f"📡 Live data fetched: `{call['function']}({call['args']})`")
                st.markdown(reply)
                st.session_state.chat_history.append({"role": "model", "text": reply})
                
                # Debugging chat history (tool calling handled in assistant.py)
                # for mes in st.session_state.chat_history:
                #     print(f'{mes}\n\n')

            except RuntimeError as e:
                error_msg = (
                    "The assistant couldn't generate a response. "
                    "This is usually a content filter or an empty reply from the model. "
                    f"Details: {e}"
                )
                st.error(error_msg)
                # Remove the user message we just added so the history stays valid
                st.session_state.chat_history.pop()
            except Exception as e:
                st.error(f"Unexpected error calling Gemini: {e}")
                st.session_state.chat_history.pop()

# Sidebar 
with st.sidebar:
    st.header("About")
    st.write(
        "This assistant uses Google's Gemini 2.5 Flash model via Vertex AI to help you plan "
        "a Royal Caribbean cruise. It can recommend itineraries, compare ships, "
        "suggest port excursions, and answer practical planning questions."
    )
    st.divider()
    st.subheader("Try asking:")
    st.markdown(
        "- *Which Royal Caribbean Group brand fits me — RCI, Celebrity, or Silversea?*\n"
        "- *We're a couple looking for a European cruise — is Celebrity worth the step up from RCI?*\n"
        "- *What's actually included in a Silversea fare vs. Celebrity?*\n"
        "- *We're stopping in Cozumel — best excursions for non-divers?*\n"
        "- *What should I pack for an Alaska sailing in July?*"
    )
    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()
