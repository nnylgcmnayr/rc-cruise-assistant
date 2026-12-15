# Royal Caribbean Group Cruise Planning Assistant

A chat assistant for planning cruises across Royal Caribbean Group's three brands: Royal Caribbean International, Celebrity Cruises, and Silversea. It helps pick a brand, ship, and itinerary, and can pull live port weather. Built with Streamlit and Gemini 2.5 Flash on Vertex AI, deployed on Google Cloud Run.

**Live demo:** https://rc-cruise-assistant-vauqp3on2q-uc.a.run.app (access code required; contact me for it)

## How It Works

```
├── app.py            # Streamlit chat UI, access-code gate, session history
├── assistant.py      # Gemini client, system prompt, function-calling loop
├── tools.py          # Tool registry: Gemini declarations + dispatch table
├── weather.py        # get_port_weather tool (Open-Meteo API, no key needed)
├── requirements.txt
└── Dockerfile        # Cloud Run container
```

Each user message sends the full chat history to Gemini. If the model asks for a tool (currently only `get_port_weather`), `assistant.py` runs it and sends the result back for a final answer. Adding a tool only touches `tools.py` and a new module, not `assistant.py`.

No API keys anywhere: Vertex AI auth uses `gcloud` Application Default Credentials locally and the Cloud Run service account in production.

## Run Locally

Requires Python 3.12+ and the [Google Cloud SDK](https://cloud.google.com/sdk/docs/install), with the Vertex AI API enabled on your project.

```bash
gcloud auth application-default login
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export GCP_PROJECT=YOUR_PROJECT_ID
export APP_PASSCODE=any-local-code   # app won't start without it

streamlit run app.py                 # http://localhost:8501
```

## Deploy to Cloud Run

Give the default compute service account Vertex AI access (once), then deploy from source:

```bash
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:$(gcloud projects describe YOUR_PROJECT_ID --format='value(projectNumber)')-compute@developer.gserviceaccount.com" \
  --role="roles/aiplatform.user"

gcloud run deploy rc-cruise-assistant \
  --source . --region us-central1 \
  --allow-unauthenticated --max-instances 1 \
  --set-env-vars GCP_PROJECT=YOUR_PROJECT_ID,APP_PASSCODE=YOUR_DEMO_CODE
```

To change the access code later without rebuilding: `gcloud run services update rc-cruise-assistant --region us-central1 --update-env-vars APP_PASSCODE=new-code`

## Keeping Hosting Cost Near Zero

The demo stays live as a portfolio project, so it's set up to cost nothing while idle:

- **Scales to zero.** Cloud Run only bills while a request is being served.
- **Access code gate.** Every chat message is a billed Gemini call, so the gate stops crawlers and strangers before any model call happens. It's a speed bump, not real auth (one shared code). I picked it over Google sign-in (Cloud Run IAM / Identity-Aware Proxy) because those require adding each viewer's account up front.
- **One container max**, which caps how much traffic abuse could generate.
- **Artifact Registry keeps only the 2 newest images**, so redeploys don't accumulate storage charges. A $5 budget alert on the project emails at 50/90/100%.
