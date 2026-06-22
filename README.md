# Royal Caribbean Group Cruise Planning Assistant

A conversational AI assistant for planning cruises across all three Royal Caribbean Group brands: Royal Caribbean International, Celebrity Cruises, and Silversea. Built with Streamlit, Google Gemini 2.5 Flash via Vertex AI, and deployed on Google Cloud Run.

## Repository Structure

```
├── app.py            # Streamlit frontend — chat UI, session state, tool call indicator
├── assistant.py      # Gemini client, system prompt, function-calling loop
├── tools.py          # Tool registry — Gemini declarations and dispatch table
├── weather.py        # Weather tool implementation — Open-Meteo API integration
├── requirements.txt  # Python dependencies
└── Dockerfile        # Cloud Run container config
```

`tools.py` acts as a registry layer: it imports tool functions from individual modules and exposes them to `assistant.py` via `TOOL_FUNCTIONS`. Adding a new tool means creating a new module (like `weather.py`) and registering it in `tools.py` — no changes required to `assistant.py`.

## Prerequisites

- Python 3.12+
- [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) (`gcloud`)
- A GCP project with the following APIs enabled:
  - `aiplatform.googleapis.com` (Vertex AI / Agent Platform)
  - `run.googleapis.com` (Cloud Run)
  - `artifactregistry.googleapis.com`
  - `cloudbuild.googleapis.com`

## Local Development

**1. Authenticate with GCP:**
```bash
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
```

**2. Create and activate a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Set the required environment variable:**
```bash
export GCP_PROJECT=YOUR_PROJECT_ID
```

**5. Run the app:**
```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

## Cloud Run Deployment

**1. Grant the Cloud Run service account Vertex AI access:**
```bash
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:$(gcloud projects describe YOUR_PROJECT_ID --format='value(projectNumber)')-compute@developer.gserviceaccount.com" \
  --role="roles/aiplatform.user"
```

**2. Deploy from source:**
```bash
gcloud run deploy rc-cruise-assistant \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars GCP_PROJECT=YOUR_PROJECT_ID
```

Cloud Run builds the container via Cloud Build and returns a live HTTPS URL on completion.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GCP_PROJECT` | Yes | GCP project ID used to route Vertex AI calls |

No API keys are stored in the codebase. Authentication is handled via GCP Application Default Credentials locally and the Cloud Run service account IAM role in production.

## Tech Stack

| Component | Technology |
|---|---|
| AI model | Gemini 2.5 Flash (Vertex AI) |
| Frontend | Streamlit |
| Deployment | Google Cloud Run |
| Weather data | Open-Meteo API (no key required) |
| Auth | GCP IAM / Application Default Credentials |
