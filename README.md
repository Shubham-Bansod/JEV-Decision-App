# LangGraph + Jev (TypeSafe) ticket router

LangGraph runs the workflow; Jev makes the typed decisions (intent, urgency, frustration) in a single request.

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export TYPESAFE_API_KEY="your-key"   # https://console.typesafe.ai/settings/keys
python app.py "My app crashes on login, please fix ASAP"
```

## Graph
START -> classify (Jev) -> refund | tech | info | human_review -> END

Routing is plain Python in `route()`: low Jev confidence (< 0.6) or `other` goes to a human.
Tune `CONFIDENCE_THRESHOLD` in `app.py`.
