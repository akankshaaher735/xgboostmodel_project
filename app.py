"""
MediCost AI - Medical Insurance Charges Predictor
Flask app serving a pre-trained XGBRegressor (xgboost.pkl).

Model inputs (exact order): age, Gender, bmi, children, smoker, region
Model output: predicted insurance charges (single float)
"""

import math
import os
import pickle
import threading

import pandas as pd
from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "xgboost.pkl"))

# Exact feature names/order the model was trained with
FEATURES = ["age", "Gender", "bmi", "children", "smoker", "region"]

# Label encodings (alphabetical, as produced by LabelEncoder)
GENDER_MAP = {"female": 0, "male": 1}
SMOKER_MAP = {"no": 0, "yes": 1}
REGION_MAP = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

_model = None
_model_error = None
_lock = threading.Lock()


def load_model():
    """Load the pickled model once; remember a clear error if it fails."""
    global _model, _model_error
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        if not os.path.isfile(MODEL_PATH):
            _model_error = (
                "Model file 'xgboost.pkl' was not found. Place it in the same "
                "folder as app.py (project root) and redeploy."
            )
            return None
        try:
            with open(MODEL_PATH, "rb") as fh:
                _model = pickle.load(fh)
            _model_error = None
        except Exception as exc:  # noqa: BLE001
            _model = None
            _model_error = f"Model file could not be loaded: {exc}"
    return _model


load_model()


def parse_number(data, key, label, low, high, integer=False):
    raw = data.get(key)
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"{label} is required.")
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a valid number.")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{label} must be a valid number.")
    if integer and value != int(value):
        raise ValueError(f"{label} must be a whole number.")
    if value < low or value > high:
        raise ValueError(f"{label} must be between {low:g} and {high:g}.")
    return int(value) if integer else value


def parse_choice(data, key, label, mapping):
    raw = str(data.get(key, "")).strip().lower()
    if raw == "":
        raise ValueError(f"{label} is required.")
    if raw not in mapping:
        raise ValueError(f"Please choose a valid option for {label}.")
    return mapping[raw]


@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/health")
def health():
    ok = load_model() is not None
    return jsonify(status="ok" if ok else "model_missing", detail=_model_error), (200 if ok else 503)


@app.route("/predict", methods=["POST"])
def predict():
    model = load_model()
    if model is None:
        return jsonify(success=False, error=_model_error or "Model is not available."), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(success=False, error="Invalid request. Please submit the form again."), 400

    try:
        row = {
            "age": parse_number(data, "age", "Age", 18, 100, integer=True),
            "Gender": parse_choice(data, "gender", "Gender", GENDER_MAP),
            "bmi": parse_number(data, "bmi", "BMI", 10, 60),
            "children": parse_number(data, "children", "Number of children", 0, 10, integer=True),
            "smoker": parse_choice(data, "smoker", "Smoker", SMOKER_MAP),
            "region": parse_choice(data, "region", "Region", REGION_MAP),
        }
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400

    try:
        frame = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
        prediction = float(model.predict(frame)[0])
        if math.isnan(prediction) or math.isinf(prediction):
            raise ValueError("The model returned an invalid value.")
    except Exception as exc:  # noqa: BLE001
        return jsonify(success=False, error=f"Prediction failed: {exc}"), 500

    return jsonify(success=True, prediction=round(prediction, 2))


# --------------------------------------------------------------------------
# Frontend (HTML + CSS + JS embedded)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MediCost AI | Insurance Charges Predictor</title>
<meta name="description" content="Predict medical insurance charges with a trained XGBoost regression model.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap" rel="stylesheet">
<script>
(function () {
  try {
    var t = localStorage.getItem("medicost-theme");
    if (t !== "light" && t !== "dark") {
      t = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    document.documentElement.setAttribute("data-theme", t);
  } catch (e) {}
})();
</script>
<style>
:root {
  --primary: #713B4B;
  --secondary: #A65F70;
  --accent: #DDAEAD;
  --bg: #F7EEE5;
  --text: #3a1f28;
  --muted: #8a6772;
  --shell: #efe1d8;
  --panel: rgba(255, 255, 255, 0.82);
  --pill: #f4e8e1;
  --pill-border: rgba(113, 59, 75, 0.12);
  --side: #713B4B;
  --side-2: #5d2f3d;
  --on-side: #F7EEE5;
  --on-side-muted: rgba(247, 238, 229, 0.65);
  --btn: #DDAEAD;
  --on-btn: #3a1f28;
  --heading: #713B4B;
  --shadow: 0 30px 70px rgba(113, 59, 75, 0.2);
  --danger: #b3261e;
  --success: #2e7d5b;
  --blob1: #DDAEAD;
  --blob2: rgba(166, 95, 112, 0.2);
  --blob3: rgba(221, 174, 173, 0.35);
}
[data-theme="dark"] {
  --bg: #170d11;
  --text: #f5e8e3;
  --muted: #c4a3ab;
  --shell: #25151b;
  --panel: rgba(46, 26, 33, 0.9);
  --pill: #35202a;
  --pill-border: rgba(221, 174, 173, 0.14);
  --side: #713B4B;
  --side-2: #55283a;
  --heading: #DDAEAD;
  --shadow: 0 30px 70px rgba(0, 0, 0, 0.55);
  --danger: #ff8a80;
  --success: #6fd3a5;
  --blob1: #713B4B;
  --blob2: rgba(166, 95, 112, 0.22);
  --blob3: rgba(113, 59, 75, 0.35);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color: var(--text);
  background: var(--bg);
  min-height: 100vh;
  line-height: 1.5;
  overflow-x: hidden;
  position: relative;
  padding: 36px 0;
}
body, .shell, .panel, .pill, .ticket, .side, .btn, .toast, .seg label, .detail {
  transition: background-color .4s ease, color .4s ease, border-color .4s ease, box-shadow .3s ease, transform .25s ease;
}
/* decorative background shapes (like the reference) */
.blob { position: fixed; border-radius: 50%; z-index: 0; pointer-events: none; }
.blob.b1 { width: 340px; height: 340px; background: var(--blob1); top: -110px; left: -90px; }
.blob.b2 { width: 620px; height: 620px; background: var(--blob2); bottom: -280px; left: -160px; }
.blob.b3 { width: 520px; height: 520px; background: var(--blob3); top: -200px; right: -140px; }

.shell {
  position: relative; z-index: 1;
  width: min(1240px, 94%); margin: 0 auto;
  display: grid; grid-template-columns: 250px 1fr;
  background: var(--shell); border-radius: 36px; box-shadow: var(--shadow);
  overflow: hidden; min-height: 760px;
}

/* ---------- Sidebar ---------- */
.side {
  background: linear-gradient(180deg, var(--side) 0%, var(--side-2) 100%);
  color: var(--on-side); padding: 34px 0 26px 22px; display: flex; flex-direction: column; border-radius: 36px 0 0 36px;
}
.profile { text-align: center; padding-right: 22px; }
.avatar {
  width: 92px; height: 92px; margin: 0 auto 14px; border-radius: 50%;
  border: 2px solid var(--accent); padding: 5px;
}
.avatar span { display: grid; place-items: center; width: 100%; height: 100%; border-radius: 50%; background: var(--accent); color: var(--primary); }
.profile h1 { font-family: "Playfair Display", serif; font-size: 1.3rem; letter-spacing: .02em; }
.profile p { font-size: .76rem; color: var(--on-side-muted); margin-top: 2px; }
.nav { margin-top: 30px; display: grid; gap: 4px; }
.nav a {
  display: flex; align-items: center; gap: 14px; padding: 14px 16px 14px 20px; text-decoration: none;
  color: var(--on-side); font-weight: 600; font-size: .82rem; letter-spacing: .06em; text-transform: uppercase; position: relative;
  border-radius: 30px 0 0 30px;
}
.nav a svg { width: 20px; height: 20px; flex-shrink: 0; color: var(--accent); }
.nav a:hover { background: rgba(255, 255, 255, 0.08); }
.nav a.active { background: var(--shell); color: var(--heading); }
.nav a.active svg { color: var(--secondary); }
.nav a.active::before, .nav a.active::after {
  content: ""; position: absolute; right: 0; width: 22px; height: 22px; background: transparent; pointer-events: none;
}
.nav a.active::before { top: -22px; border-bottom-right-radius: 22px; box-shadow: 8px 8px 0 8px var(--shell); }
.nav a.active::after { bottom: -22px; border-top-right-radius: 22px; box-shadow: 8px -8px 0 8px var(--shell); }
.side-bottom { margin-top: auto; padding-right: 22px; }
.side-title { font-size: .72rem; letter-spacing: .1em; color: var(--accent); font-weight: 700; text-transform: uppercase; margin-bottom: 10px; }
.dotmap {
  position: relative; height: 130px; border-radius: 18px; overflow: hidden; padding: 14px;
  background-color: rgba(0, 0, 0, 0.16);
  background-image: radial-gradient(rgba(247, 238, 229, 0.28) 1.3px, transparent 1.5px);
  background-size: 9px 9px;
}
.dotmap svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.dotmap .stat { position: relative; display: flex; justify-content: space-between; gap: 8px; }
.dotmap .stat div { font-size: .68rem; color: var(--on-side-muted); line-height: 1.2; }
.dotmap .stat b { display: block; font-size: 1.15rem; color: var(--on-side); }
.side-toggle { margin-top: 18px; display: flex; align-items: center; justify-content: space-between; font-size: .76rem; color: var(--on-side-muted); }

/* Theme toggle */
.theme-toggle {
  position: relative; width: 62px; height: 32px; border-radius: 999px; border: 1px solid rgba(255,255,255,.25);
  background: linear-gradient(135deg, #DDAEAD, #F7EEE5); cursor: pointer; padding: 0; flex-shrink: 0;
}
[data-theme="dark"] .theme-toggle { background: linear-gradient(135deg, #713B4B, #2b1720); }
.theme-toggle .knob {
  position: absolute; top: 3px; left: 3px; width: 24px; height: 24px; border-radius: 50%;
  background: #713B4B; color: #F7EEE5; display: grid; place-items: center;
  transition: transform .35s cubic-bezier(.68,-.3,.27,1.3), background .3s ease;
  box-shadow: 0 3px 8px rgba(0,0,0,.25);
}
[data-theme="dark"] .theme-toggle .knob { transform: translateX(30px); background: #F7EEE5; color: #713B4B; }
.theme-toggle svg { width: 15px; height: 15px; }
.theme-toggle .moon { display: none; }
[data-theme="dark"] .theme-toggle .sun { display: none; }
[data-theme="dark"] .theme-toggle .moon { display: block; }

/* ---------- Main ---------- */
.main { padding: 34px 34px 26px; min-width: 0; }
.intro { margin-bottom: 18px; }
.intro .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; background: var(--pill); border: 1px solid var(--pill-border); color: var(--secondary); font-weight: 700; font-size: .7rem; letter-spacing: .08em; margin-bottom: 8px; }
.intro h2 { font-family: "Playfair Display", serif; font-size: clamp(1.6rem, 3vw, 2.15rem); color: var(--heading); line-height: 1.15; }
.intro p { color: var(--muted); font-size: .92rem; margin-top: 6px; max-width: 640px; }

.panel { background: var(--panel); border-radius: 26px; padding: 22px 24px; box-shadow: 0 10px 30px rgba(113, 59, 75, 0.08); }
.form-rows { display: grid; gap: 16px; }
.row { display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-end; }
.field { display: flex; flex-direction: column; gap: 5px; flex: 1 1 150px; min-width: 0; }
.field > label, .field > .lab { font-size: .66rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); padding-left: 6px; }
.pill {
  display: flex; align-items: center; gap: 10px; height: 48px; padding: 0 16px; border-radius: 999px;
  background: var(--pill); border: 1.5px solid var(--pill-border); color: var(--text);
}
.pill svg { width: 18px; height: 18px; color: var(--primary); flex-shrink: 0; }
[data-theme="dark"] .pill svg { color: var(--accent); }
.pill input, .pill select {
  flex: 1; min-width: 0; width: 100%; background: transparent; border: none; outline: none; color: var(--text);
  font: inherit; font-weight: 600; font-size: .88rem; height: 100%;
}
.pill input::placeholder { color: var(--muted); font-weight: 500; }
.pill select { appearance: none; -webkit-appearance: none; cursor: pointer; }
.pill select option { color: #3a1f28; background: #fff; }
.pill.sel::after { content: ""; width: 8px; height: 8px; border-right: 2px solid var(--secondary); border-bottom: 2px solid var(--secondary); transform: rotate(45deg) translateY(-2px); flex-shrink: 0; }
.pill:focus-within { border-color: var(--secondary); box-shadow: 0 0 0 4px rgba(166, 95, 112, .18); }
.field.invalid .pill, .field.invalid .seg { border-color: var(--danger); }
.err { display: none; font-size: .74rem; color: var(--danger); padding-left: 8px; }
.field.invalid .err { display: block; }

/* Segmented controls (ONE WAY / ROUND TRIP pattern) */
.seg { display: flex; height: 48px; border-radius: 999px; background: var(--pill); border: 1.5px solid var(--pill-border); padding: 4px; }
.seg input { position: absolute; opacity: 0; pointer-events: none; }
.seg label {
  flex: 1; display: grid; place-items: center; border-radius: 999px; cursor: pointer; padding: 0 14px;
  font-size: .72rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: var(--muted); white-space: nowrap;
}
.seg label:hover { color: var(--text); }
.seg input:checked + label { background: var(--side); color: var(--on-side); box-shadow: 0 5px 12px rgba(113, 59, 75, .3); }
.seg input:focus-visible + label { outline: 2px solid var(--secondary); outline-offset: 2px; }

.btn { border: none; cursor: pointer; font: inherit; font-weight: 800; font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; border-radius: 999px; height: 48px; padding: 0 28px; display: inline-flex; align-items: center; justify-content: center; gap: 10px; }
.btn-main { background: var(--btn); color: var(--on-btn); box-shadow: 0 8px 18px rgba(166, 95, 112, .35); min-width: 150px; }
.btn-main:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 12px 24px rgba(166, 95, 112, .45); }
.btn-main:disabled { opacity: .85; cursor: wait; }
.btn-ghost { background: var(--panel); color: var(--heading); border: 1.5px solid var(--pill-border); height: 40px; padding: 0 20px; font-size: .7rem; }
.btn-ghost:hover { border-color: var(--secondary); transform: translateY(-1px); }
.spinner { width: 16px; height: 16px; border: 3px solid rgba(58, 31, 40, .25); border-top-color: var(--on-btn); border-radius: 50%; animation: spin .8s linear infinite; display: none; }
.loading .spinner { display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }

/* ---------- Results area ---------- */
.results-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin: 26px 0 14px; }
.results-head h3 { font-size: .95rem; letter-spacing: .1em; text-transform: uppercase; color: var(--heading); }
.results-tools { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.sortpill { height: 40px; padding: 0 16px; background: var(--panel); border-radius: 999px; border: 1.5px solid var(--pill-border); }
.sortpill select { font-size: .7rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; }
.results-grid { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 18px; align-items: start; }
.tickets { display: grid; gap: 12px; }

.ticket {
  position: relative; display: grid; grid-template-columns: 56px 1fr 1.1fr 1fr auto; gap: 14px; align-items: center;
  background: var(--panel); border-radius: 20px; padding: 14px 18px 14px 14px; box-shadow: 0 8px 22px rgba(113, 59, 75, .08);
  animation: pop .45s ease; border: 2px solid transparent; cursor: pointer;
}
.ticket::before, .ticket::after { content: ""; position: absolute; right: -11px; width: 22px; height: 22px; border-radius: 50%; background: var(--shell); }
.ticket::before { top: -11px; } .ticket::after { bottom: -11px; }
.ticket:hover { transform: translateY(-2px); }
.ticket.selected { border-color: var(--secondary); }
.t-badge { width: 46px; height: 46px; border-radius: 50%; display: grid; place-items: center; background: var(--side); color: var(--on-side); font-weight: 800; font-size: .95rem; }
.t-col small { display: block; font-size: .62rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.t-col b { display: block; font-size: 1.35rem; font-weight: 600; color: var(--heading); line-height: 1.15; }
.t-col span { font-size: .74rem; color: var(--muted); font-weight: 600; }
.t-mid { text-align: center; }
.t-mid .hl { display: block; font-size: .7rem; font-weight: 800; color: var(--secondary); letter-spacing: .05em; }
.t-mid .st { display: block; font-size: .64rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.t-price { text-align: right; display: grid; gap: 6px; justify-items: end; }
.t-price b { font-size: 1.05rem; color: var(--heading); font-weight: 800; }
.t-price .view { border: none; cursor: pointer; font: inherit; font-size: .62rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; padding: 7px 18px; border-radius: 999px; background: var(--btn); color: var(--on-btn); }
.t-price .view:hover { filter: brightness(.95); }
.tickets-empty { background: var(--panel); border-radius: 20px; padding: 34px 20px; text-align: center; color: var(--muted); font-size: .92rem; }
.tickets-empty .ic { width: 54px; height: 54px; border-radius: 50%; background: var(--side); color: var(--on-side); display: grid; place-items: center; margin: 0 auto 12px; }
@keyframes pop { from { opacity: 0; transform: translateY(12px) scale(.98); } to { opacity: 1; transform: none; } }

/* ---------- Detail panel (right) ---------- */
.detail { background: linear-gradient(180deg, var(--side) 0%, var(--side-2) 100%); color: var(--on-side); border-radius: 26px; overflow: hidden; box-shadow: 0 14px 34px rgba(113, 59, 75, .28); position: sticky; top: 20px; }
.d-top { padding: 22px 22px 8px; }
.d-head { display: grid; grid-template-columns: 1fr auto 1fr; gap: 8px; align-items: end; }
.d-head small { display: block; font-size: .62rem; letter-spacing: .12em; color: var(--on-side-muted); font-weight: 700; }
.d-head b { display: block; font-size: 1.55rem; font-weight: 600; line-height: 1.15; }
.d-head .mid { text-align: center; font-size: .66rem; letter-spacing: .08em; color: var(--on-side-muted); font-weight: 700; text-transform: uppercase; padding-bottom: 5px; }
.d-head .end { text-align: right; }
.d-amount { font-family: "Playfair Display", serif; font-size: clamp(1.9rem, 3.4vw, 2.5rem); color: var(--accent); }
.d-chart { margin: 14px 22px 18px; height: 150px; border-radius: 16px; position: relative; overflow: hidden;
  background-color: rgba(0, 0, 0, .16);
  background-image: radial-gradient(rgba(247, 238, 229, 0.22) 1.3px, transparent 1.5px); background-size: 9px 9px; }
.d-chart svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.d-chart .none { position: absolute; inset: 0; display: grid; place-items: center; text-align: center; padding: 0 20px; font-size: .78rem; color: var(--on-side-muted); }
.d-lower { background: rgba(0, 0, 0, .2); padding: 18px 22px 22px; }
.d-seg { display: flex; background: rgba(0, 0, 0, .18); border-radius: 999px; padding: 4px; margin-bottom: 18px; }
.d-seg button { flex: 1; border: none; background: transparent; color: var(--on-side-muted); font: inherit; font-size: .62rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; padding: 8px 4px; border-radius: 999px; cursor: pointer; }
.d-seg button.on { background: var(--btn); color: var(--on-btn); }
.d-lab { font-size: .62rem; letter-spacing: .1em; font-weight: 700; color: var(--on-side-muted); text-transform: uppercase; margin-bottom: 10px; }
.d-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.d-stats div { background: rgba(0, 0, 0, .18); border-radius: 14px; padding: 10px 6px; text-align: center; }
.d-stats b { display: block; font-size: .8rem; color: var(--accent); }
.d-stats small { font-size: .58rem; letter-spacing: .08em; text-transform: uppercase; color: var(--on-side-muted); font-weight: 700; }
.d-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
.d-chips span { background: rgba(0, 0, 0, .18); border-radius: 999px; padding: 5px 11px; font-size: .68rem; font-weight: 600; }

/* About */
.about { margin-top: 22px; }
.about h3 { font-size: .95rem; letter-spacing: .1em; text-transform: uppercase; color: var(--heading); margin-bottom: 8px; }
.about p { color: var(--muted); font-size: .9rem; }
.foot { margin-top: 22px; text-align: center; color: var(--muted); font-size: .78rem; }
.foot b { color: var(--heading); }

/* Toasts */
.toasts { position: fixed; top: 18px; right: 18px; z-index: 100; display: grid; gap: 10px; width: min(360px, calc(100% - 36px)); }
.toast { display: flex; gap: 12px; align-items: flex-start; padding: 14px 16px; border-radius: 16px; background: var(--panel); color: var(--text); border-left: 5px solid var(--success); box-shadow: var(--shadow); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); animation: slide .4s ease; font-size: .88rem; }
.toast.error { border-left-color: var(--danger); }
.toast b { display: block; color: var(--heading); }
.toast.hide { opacity: 0; transform: translateX(30px); }
@keyframes slide { from { opacity: 0; transform: translateX(40px); } to { opacity: 1; transform: none; } }

/* ---------- Responsive ---------- */
@media (max-width: 1080px) {
  .results-grid { grid-template-columns: 1fr; }
  .detail { position: static; }
}
@media (max-width: 900px) {
  body { padding: 16px 0; }
  .shell { grid-template-columns: 1fr; border-radius: 28px; min-height: 0; }
  .side { flex-direction: row; align-items: center; flex-wrap: wrap; gap: 10px 16px; padding: 14px 18px; border-radius: 28px 28px 0 0; }
  .profile { display: flex; align-items: center; gap: 10px; padding: 0; text-align: left; }
  .avatar { width: 42px; height: 42px; margin: 0; padding: 3px; }
  .profile p { display: none; }
  .profile h1 { font-size: 1.1rem; }
  .nav { margin: 0; display: flex; gap: 4px; order: 3; width: 100%; overflow-x: auto; }
  .nav a { border-radius: 999px; padding: 10px 14px; font-size: .7rem; white-space: nowrap; }
  .nav a.active::before, .nav a.active::after { display: none; }
  .nav a span { display: none; }
  .nav a.active span { display: inline; }
  .side-bottom { margin: 0 0 0 auto; padding: 0; }
  .side-bottom .side-title, .side-bottom .dotmap { display: none; }
  .side-toggle { margin: 0; }
  .side-toggle > span { display: none; }
  .main { padding: 22px 16px 20px; }
}
@media (max-width: 640px) {
  .ticket { grid-template-columns: 46px 1fr auto; row-gap: 10px; }
  .ticket .t-mid { grid-column: 2 / 3; text-align: left; }
  .ticket .t-region { grid-column: 1 / 3; grid-row: 2; padding-left: 0; }
  .ticket .t-price { grid-column: 3; grid-row: 1 / 3; }
  .panel { padding: 18px 16px; }
  .btn-main { width: 100%; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <symbol id="i-grid" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></symbol>
    <symbol id="i-pulse" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l2-6 4 12 2-6h6"/></symbol>
    <symbol id="i-clock" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></symbol>
    <symbol id="i-info" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/></symbol>
    <symbol id="i-cal" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/></symbol>
    <symbol id="i-scale" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M5 7h14M5 7l-3 7a3 3 0 0 0 6 0zM19 7l-3 7a3 3 0 0 0 6 0zM8 21h8"/></symbol>
    <symbol id="i-users" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c.6-3.6 3.2-5.5 6.5-5.5s5.9 1.9 6.5 5.5M16 4.8a3.5 3.5 0 0 1 0 6.4M18 14.8c2 .7 3.2 2.3 3.5 5.2"/></symbol>
    <symbol id="i-pin" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21s7-6.2 7-11.5A7 7 0 0 0 5 9.5C5 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.5"/></symbol>
    <symbol id="i-heart" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z"/></symbol>
    <symbol id="i-chart" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></symbol>
    <symbol id="i-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
    <symbol id="i-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></symbol>
  </defs>
</svg>

<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>

<div class="shell" id="top">
  <!-- Sidebar -->
  <aside class="side">
    <div class="profile">
      <div class="avatar"><span><svg width="34" height="34"><use href="#i-heart"/></svg></span></div>
      <h1>MediCost AI</h1>
      <p>XGBoost insurance predictor</p>
    </div>
    <nav class="nav" id="nav">
      <a href="#top" data-target="top" class="active"><svg><use href="#i-grid"/></svg><span>Dashboard</span></a>
      <a href="#predict" data-target="predict"><svg><use href="#i-pulse"/></svg><span>Predict</span></a>
      <a href="#results" data-target="results"><svg><use href="#i-clock"/></svg><span>History</span></a>
      <a href="#about" data-target="about"><svg><use href="#i-info"/></svg><span>About</span></a>
    </nav>
    <div class="side-bottom">
      <div class="side-title">Session activity</div>
      <div class="dotmap">
        <svg viewBox="0 0 200 130" preserveAspectRatio="none" aria-hidden="true">
          <path d="M10 110 Q60 20 110 70 T190 30" fill="none" stroke="#DDAEAD" stroke-width="1.6" stroke-dasharray="4 3" opacity=".85"/>
          <circle cx="10" cy="110" r="3.5" fill="#DDAEAD"/><circle cx="110" cy="70" r="3.5" fill="#DDAEAD"/><circle cx="190" cy="30" r="3.5" fill="#DDAEAD"/>
        </svg>
        <div class="stat">
          <div><b id="sCount">0</b>predictions</div>
          <div style="text-align:right"><b id="sAvg">&ndash;</b>average</div>
        </div>
      </div>
      <div class="side-toggle">
        <span>Light / Dark</span>
        <button id="themeToggle" class="theme-toggle" type="button" aria-label="Toggle light and dark mode" title="Toggle theme">
          <span class="knob">
            <svg class="sun"><use href="#i-sun"/></svg>
            <svg class="moon"><use href="#i-moon"/></svg>
          </span>
        </button>
      </div>
    </div>
  </aside>

  <!-- Main -->
  <main class="main">
    <div class="intro">
      <span class="badge">XGBOOST REGRESSION MODEL</span>
      <h2>Estimate your medical insurance charges</h2>
      <p>A trained XGBoost regressor predicts annual insurance charges from six personal and lifestyle factors, instantly and privately.</p>
    </div>

    <section class="panel" id="predict">
      <form id="form" novalidate>
        <div class="form-rows">
          <div class="row">
            <div class="field" data-field="age">
              <label for="age">Age</label>
              <div class="pill"><svg><use href="#i-cal"/></svg><input id="age" name="age" type="number" inputmode="numeric" min="18" max="100" step="1" placeholder="18 to 100"></div>
              <span class="err"></span>
            </div>
            <div class="field" data-field="bmi">
              <label for="bmi">BMI</label>
              <div class="pill"><svg><use href="#i-scale"/></svg><input id="bmi" name="bmi" type="number" inputmode="decimal" min="10" max="60" step="0.01" placeholder="e.g. 27.5"></div>
              <span class="err"></span>
            </div>
            <div class="field" data-field="children">
              <label for="children">Children</label>
              <div class="pill"><svg><use href="#i-users"/></svg><input id="children" name="children" type="number" inputmode="numeric" min="0" max="10" step="1" placeholder="0 to 10"></div>
              <span class="err"></span>
            </div>
            <div class="field" data-field="region">
              <label for="region">Region</label>
              <div class="pill sel"><svg><use href="#i-pin"/></svg>
                <select id="region" name="region">
                  <option value="">Select region</option>
                  <option value="northeast">Northeast</option>
                  <option value="northwest">Northwest</option>
                  <option value="southeast">Southeast</option>
                  <option value="southwest">Southwest</option>
                </select>
              </div>
              <span class="err"></span>
            </div>
          </div>
          <div class="row">
            <div class="field" data-field="gender" style="flex:1 1 230px">
              <span class="lab">Gender</span>
              <div class="seg" role="radiogroup" aria-label="Gender">
                <input type="radio" id="g-female" name="gender" value="female"><label for="g-female">Female</label>
                <input type="radio" id="g-male" name="gender" value="male"><label for="g-male">Male</label>
              </div>
              <span class="err"></span>
            </div>
            <div class="field" data-field="smoker" style="flex:1 1 230px">
              <span class="lab">Smoker</span>
              <div class="seg" role="radiogroup" aria-label="Smoker">
                <input type="radio" id="s-no" name="smoker" value="no"><label for="s-no">Non-smoker</label>
                <input type="radio" id="s-yes" name="smoker" value="yes"><label for="s-yes">Smoker</label>
              </div>
              <span class="err"></span>
            </div>
            <div class="field" style="flex:0 0 auto; flex-direction:row; gap:10px">
              <button id="predictBtn" class="btn btn-main" type="submit"><span class="spinner"></span><span class="btn-text">Predict</span></button>
              <button id="resetBtn" class="btn btn-ghost" type="button" style="height:48px">Reset</button>
            </div>
          </div>
        </div>
      </form>
    </section>

    <section id="results">
      <div class="results-head">
        <h3>Result (<span id="count">0</span>)</h3>
        <div class="results-tools">
          <button id="clearHistory" class="btn btn-ghost" type="button">Clear history</button>
          <div class="pill sel sortpill">
            <select id="sort" aria-label="Sort predictions">
              <option value="new">Newest first</option>
              <option value="high">Highest charges</option>
              <option value="low">Lowest charges</option>
            </select>
          </div>
        </div>
      </div>
      <div class="results-grid">
        <div class="tickets" id="tickets"></div>
        <aside class="detail" id="detail" aria-live="polite">
          <div class="d-top">
            <div class="d-head">
              <div><small>PROFILE</small><b id="dAge">&ndash;</b></div>
              <div class="mid" id="dMid">Awaiting</div>
              <div class="end"><small>BMI</small><b id="dBmi">&ndash;</b></div>
            </div>
            <div style="margin-top:14px"><small style="font-size:.62rem;letter-spacing:.12em;color:var(--on-side-muted);font-weight:700">ESTIMATED ANNUAL CHARGES</small>
              <div class="d-amount" id="dAmount">$0.00</div></div>
          </div>
          <div class="d-chart" id="dChart"></div>
          <div class="d-lower">
            <div class="d-lab">Show in list</div>
            <div class="d-seg" id="dFilter">
              <button type="button" data-f="all" class="on">All</button>
              <button type="button" data-f="yes">Smoker</button>
              <button type="button" data-f="no">Non-smoker</button>
            </div>
            <div class="d-lab">Details</div>
            <div class="d-chips" id="dChips"><span>No prediction yet</span></div>
            <div class="d-lab">Session charges</div>
            <div class="d-stats">
              <div><b id="dLow">&ndash;</b><small>Lowest</small></div>
              <div><b id="dAvg">&ndash;</b><small>Average</small></div>
              <div><b id="dHigh">&ndash;</b><small>Highest</small></div>
            </div>
          </div>
        </aside>
      </div>
    </section>

    <section class="panel about" id="about">
      <h3>About this project</h3>
      <p>This web app serves a pre-trained <b>XGBRegressor</b> that predicts medical insurance charges from age, gender, BMI, number of children, smoking status and region. The model is loaded as-is from a pickle file and is never retrained in the app. Smoking status is by far the strongest factor in the model, followed by BMI and age. Predictions are estimates for educational purposes only.</p>
    </section>

    <div class="foot"><b>MediCost AI</b> &middot; Built with Flask, XGBoost and Pandas &middot; Deployed on Render</div>
  </main>
</div>

<div id="toasts" class="toasts" aria-live="polite"></div>

<script>
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var form = $("form"), btn = $("predictBtn"), btnText = btn.querySelector(".btn-text");
  var toasts = $("toasts");

  var history = [];
  try { history = JSON.parse(sessionStorage.getItem("medicost-history") || "[]"); } catch (e) { history = []; }
  if (!Array.isArray(history)) history = [];
  var selectedId = history.length ? history[0].id : null;
  var filter = "all";

  var LABELS = { female: "Female", male: "Male", yes: "Smoker", no: "Non-smoker",
                 northeast: "Northeast", northwest: "Northwest", southeast: "Southeast", southwest: "Southwest" };

  /* ---------- Theme ---------- */
  $("themeToggle").addEventListener("click", function () {
    var root = document.documentElement;
    var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("medicost-theme", next); } catch (e) {}
  });

  /* ---------- Sidebar navigation ---------- */
  var navLinks = document.querySelectorAll("#nav a");
  Array.prototype.forEach.call(navLinks, function (a) {
    a.addEventListener("click", function (ev) {
      ev.preventDefault();
      var el = $(a.getAttribute("data-target"));
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      Array.prototype.forEach.call(navLinks, function (x) { x.classList.remove("active"); });
      a.classList.add("active");
    });
  });

  /* ---------- Toasts ---------- */
  function toast(title, message, type) {
    var el = document.createElement("div");
    el.className = "toast" + (type === "error" ? " error" : "");
    var box = document.createElement("div");
    var b = document.createElement("b"); b.textContent = title;
    var s = document.createElement("span"); s.textContent = message;
    box.appendChild(b); box.appendChild(s); el.appendChild(box);
    toasts.appendChild(el);
    setTimeout(function () {
      el.classList.add("hide");
      setTimeout(function () { if (el.parentNode) el.parentNode.removeChild(el); }, 400);
    }, 4500);
  }

  /* ---------- Validation ---------- */
  function setError(name, msg) {
    var f = form.querySelector('[data-field="' + name + '"]');
    f.classList.add("invalid");
    f.querySelector(".err").textContent = msg;
  }
  function clearErrors() {
    var fs = form.querySelectorAll(".field[data-field]");
    for (var i = 0; i < fs.length; i++) { fs[i].classList.remove("invalid"); fs[i].querySelector(".err").textContent = ""; }
  }
  function numberCheck(name, label, low, high, integer) {
    var raw = form.elements[name].value.trim();
    if (raw === "") { setError(name, label + " is required."); return null; }
    var v = Number(raw);
    if (!isFinite(v)) { setError(name, label + " must be a valid number."); return null; }
    if (integer && Math.floor(v) !== v) { setError(name, label + " must be a whole number."); return null; }
    if (v < low || v > high) { setError(name, label + " must be between " + low + " and " + high + "."); return null; }
    return v;
  }
  function choiceCheck(name, msg) {
    var v = form.elements[name].value;
    if (!v) { setError(name, msg); return null; }
    return v;
  }
  function validate() {
    clearErrors();
    var data = {
      age: numberCheck("age", "Age", 18, 100, true),
      gender: choiceCheck("gender", "Please select a gender."),
      bmi: numberCheck("bmi", "BMI", 10, 60, false),
      children: numberCheck("children", "Children", 0, 10, true),
      smoker: choiceCheck("smoker", "Please select smoking status."),
      region: choiceCheck("region", "Please select a region.")
    };
    for (var k in data) { if (data[k] === null) return null; }
    return data;
  }

  /* ---------- Formatting ---------- */
  function money(n) { return "$" + Number(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }); }
  function moneyShort(n) { return "$" + Math.round(n).toLocaleString("en-US"); }
  function bmiCategory(b) {
    if (b < 18.5) return "Underweight";
    if (b < 25) return "Normal weight";
    if (b < 30) return "Overweight";
    return "Obese";
  }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  /* ---------- Rendering ---------- */
  function save() { try { sessionStorage.setItem("medicost-history", JSON.stringify(history)); } catch (e) {} }

  function visibleList() {
    var list = history.filter(function (e) { return filter === "all" || e.smoker === filter; });
    var mode = $("sort").value;
    if (mode === "high") list.sort(function (a, b) { return b.prediction - a.prediction; });
    else if (mode === "low") list.sort(function (a, b) { return a.prediction - b.prediction; });
    return list;
  }

  function renderTickets() {
    var wrap = $("tickets");
    wrap.innerHTML = "";
    var list = visibleList();
    $("count").textContent = list.length;
    if (!list.length) {
      var empty = el("div", "tickets-empty");
      var ic = el("div", "ic");
      ic.innerHTML = '<svg width="26" height="26"><use href="#i-chart"/></svg>';
      empty.appendChild(ic);
      empty.appendChild(document.createTextNode(history.length
        ? "No predictions match this filter."
        : "No predictions yet. Fill in the form above and press Predict to see your estimate here."));
      wrap.appendChild(empty);
      return;
    }
    list.forEach(function (e) {
      var t = el("div", "ticket" + (e.id === selectedId ? " selected" : ""));
      t.appendChild(el("div", "t-badge", "#" + e.n));

      var c1 = el("div", "t-col");
      c1.appendChild(el("small", "", "Age"));
      c1.appendChild(el("b", "", String(e.age)));
      c1.appendChild(el("span", "", LABELS[e.gender] + " \u00B7 " + e.time));
      t.appendChild(c1);

      var mid = el("div", "t-col t-mid");
      mid.appendChild(el("span", "hl", "BMI " + e.bmi));
      mid.appendChild(el("span", "st", bmiCategory(e.bmi)));
      mid.appendChild(el("span", "st", LABELS[e.smoker]));
      t.appendChild(mid);

      var c3 = el("div", "t-col t-region");
      c3.appendChild(el("small", "", "Region"));
      c3.appendChild(el("b", "", LABELS[e.region]));
      c3.appendChild(el("span", "", e.children + (e.children === 1 ? " child" : " children")));
      t.appendChild(c3);

      var p = el("div", "t-price");
      p.appendChild(el("b", "", moneyShort(e.prediction)));
      var v = el("button", "view", "View");
      v.type = "button";
      p.appendChild(v);
      t.appendChild(p);

      t.addEventListener("click", function () { selectedId = e.id; renderAll(); });
      wrap.appendChild(t);
    });
  }

  function renderChart(sel) {
    var box = $("dChart");
    box.innerHTML = "";
    var items = history.slice(0, 12).reverse();
    if (!items.length) {
      box.appendChild(el("div", "none", "Your session predictions will be charted here."));
      return;
    }
    var NS = "http://www.w3.org/2000/svg";
    var W = 300, H = 150, pad = 18;
    var svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("preserveAspectRatio", "none");
    var max = Math.max.apply(null, items.map(function (x) { return x.prediction; }));
    if (max <= 0) max = 1;
    var slot = (W - pad * 2) / items.length;
    var bw = Math.min(26, slot * 0.6);
    items.forEach(function (x, i) {
      var h = Math.max(6, (x.prediction / max) * (H - pad * 2 - 10));
      var rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", pad + i * slot + (slot - bw) / 2);
      rect.setAttribute("y", H - pad - h);
      rect.setAttribute("width", bw);
      rect.setAttribute("height", h);
      rect.setAttribute("rx", 5);
      rect.setAttribute("fill", sel && x.id === sel.id ? "#DDAEAD" : "rgba(247,238,229,0.35)");
      var tt = document.createElementNS(NS, "title");
      tt.textContent = "#" + x.n + ": " + money(x.prediction);
      rect.appendChild(tt);
      svg.appendChild(rect);
    });
    box.appendChild(svg);
  }

  function renderDetail() {
    var sel = null;
    for (var i = 0; i < history.length; i++) { if (history[i].id === selectedId) { sel = history[i]; break; } }
    if (!sel && history.length) { sel = history[0]; selectedId = sel.id; }

    $("dAge").textContent = sel ? sel.age + " yrs" : "\u2013";
    $("dBmi").textContent = sel ? String(sel.bmi) : "\u2013";
    $("dMid").textContent = sel ? LABELS[sel.smoker] : "Awaiting";
    $("dAmount").textContent = sel ? money(sel.prediction) : "$0.00";

    var chips = $("dChips");
    chips.innerHTML = "";
    if (sel) {
      [LABELS[sel.gender], bmiCategory(sel.bmi), sel.children + (sel.children === 1 ? " child" : " children"), LABELS[sel.region]]
        .forEach(function (t) { chips.appendChild(el("span", "", t)); });
    } else {
      chips.appendChild(el("span", "", "No prediction yet"));
    }

    if (history.length) {
      var vals = history.map(function (x) { return x.prediction; });
      var sum = vals.reduce(function (a, b) { return a + b; }, 0);
      $("dLow").textContent = moneyShort(Math.min.apply(null, vals));
      $("dHigh").textContent = moneyShort(Math.max.apply(null, vals));
      $("dAvg").textContent = moneyShort(sum / vals.length);
    } else {
      $("dLow").textContent = $("dAvg").textContent = $("dHigh").textContent = "\u2013";
    }
    renderChart(sel);
  }

  function renderSide() {
    $("sCount").textContent = history.length;
    if (history.length) {
      var sum = history.reduce(function (a, b) { return a + b.prediction; }, 0);
      $("sAvg").textContent = moneyShort(sum / history.length);
    } else {
      $("sAvg").textContent = "\u2013";
    }
  }

  function renderAll() { renderTickets(); renderDetail(); renderSide(); }

  /* ---------- Submit ---------- */
  function setLoading(on) {
    btn.disabled = on;
    btn.classList.toggle("loading", on);
    btnText.textContent = on ? "Predicting" : "Predict";
  }

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var data = validate();
    if (!data) { toast("Check your inputs", "Please fix the highlighted fields and try again.", "error"); return; }
    setLoading(true);
    fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) })
      .then(function (res) { return res.json().catch(function () { return { success: false, error: "Unexpected server response." }; }); })
      .then(function (out) {
        if (!out.success) { toast("Prediction failed", out.error || "Something went wrong.", "error"); return; }
        var entry = {
          id: String(Date.now()) + Math.random().toString(36).slice(2, 6),
          n: (history.length ? history[0].n : 0) + 1,
          age: data.age, gender: data.gender, bmi: data.bmi, children: data.children,
          smoker: data.smoker, region: data.region, prediction: out.prediction,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
        };
        history.unshift(entry);
        if (history.length > 20) history.pop();
        selectedId = entry.id;
        save();
        renderAll();
        toast("Prediction ready", "Estimated annual charges: " + money(out.prediction), "success");
        $("results").scrollIntoView({ behavior: "smooth", block: "start" });
      })
      .catch(function () { toast("Network error", "Could not reach the server. Please try again.", "error"); })
      .then(function () { setLoading(false); });
  });

  /* ---------- Controls ---------- */
  $("resetBtn").addEventListener("click", function () {
    form.reset();
    clearErrors();
    toast("Form cleared", "You can enter new details now.", "success");
  });
  $("clearHistory").addEventListener("click", function () {
    if (!history.length) { toast("Nothing to clear", "There are no predictions in this session yet.", "error"); return; }
    history = []; selectedId = null; save(); renderAll();
    toast("History cleared", "Session history has been removed.", "success");
  });
  $("sort").addEventListener("change", renderTickets);
  $("dFilter").addEventListener("click", function (ev) {
    var b = ev.target.closest("button[data-f]");
    if (!b) return;
    filter = b.getAttribute("data-f");
    Array.prototype.forEach.call($("dFilter").children, function (x) { x.classList.toggle("on", x === b); });
    renderTickets();
  });
  form.addEventListener("input", function (ev) {
    var f = ev.target.closest(".field[data-field]");
    if (f) f.classList.remove("invalid");
  });

  renderAll();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
