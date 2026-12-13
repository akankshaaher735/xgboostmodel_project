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
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap" rel="stylesheet">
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
  --muted: #7d5a65;
  --card: rgba(255, 255, 255, 0.62);
  --card-border: rgba(113, 59, 75, 0.14);
  --input-bg: rgba(255, 255, 255, 0.85);
  --shadow: 0 18px 50px rgba(113, 59, 75, 0.16);
  --bg-grad: radial-gradient(900px 500px at 10% -10%, rgba(221,174,173,.75), transparent 60%),
             radial-gradient(800px 500px at 100% 10%, rgba(166,95,112,.28), transparent 60%),
             linear-gradient(160deg, #F7EEE5 0%, #f2e0d8 100%);
  --hero-grad: linear-gradient(135deg, #713B4B 0%, #A65F70 100%);
  --danger: #b3261e;
  --success: #2e7d5b;
}
[data-theme="dark"] {
  --primary: #DDAEAD;
  --secondary: #A65F70;
  --accent: #713B4B;
  --bg: #1a0f13;
  --text: #f5e8e3;
  --muted: #c4a3ab;
  --card: rgba(46, 26, 33, 0.66);
  --card-border: rgba(221, 174, 173, 0.16);
  --input-bg: rgba(26, 15, 19, 0.75);
  --shadow: 0 18px 50px rgba(0, 0, 0, 0.5);
  --bg-grad: radial-gradient(900px 500px at 10% -10%, rgba(113,59,75,.65), transparent 60%),
             radial-gradient(800px 500px at 100% 10%, rgba(166,95,112,.25), transparent 60%),
             linear-gradient(160deg, #1a0f13 0%, #271419 100%);
  --hero-grad: linear-gradient(135deg, #713B4B 0%, #A65F70 100%);
  --danger: #ff8a80;
  --success: #6fd3a5;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color: var(--text);
  background: var(--bg-grad) fixed;
  background-color: var(--bg);
  min-height: 100vh;
  line-height: 1.55;
  transition: background-color .4s ease, color .4s ease;
}
body, .card, .field input, .field select, .navbar, .btn, .toast, .history-item {
  transition: background-color .4s ease, color .4s ease, border-color .4s ease, box-shadow .3s ease, transform .25s ease;
}
.container { width: min(1120px, 92%); margin: 0 auto; }

/* Navbar */
.navbar {
  position: sticky; top: 0; z-index: 50;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  background: var(--card);
  border-bottom: 1px solid var(--card-border);
}
.nav-inner { display: flex; align-items: center; justify-content: space-between; padding: 14px 0; }
.brand { display: flex; align-items: center; gap: 10px; font-family: "Playfair Display", serif; font-size: 1.35rem; font-weight: 700; color: var(--primary); text-decoration: none; }
.brand-logo { width: 38px; height: 38px; border-radius: 12px; background: var(--hero-grad); display: grid; place-items: center; color: #fff; box-shadow: 0 6px 16px rgba(113,59,75,.35); }
.nav-right { display: flex; align-items: center; gap: 18px; }
.nav-links { display: flex; gap: 20px; }
.nav-links a { color: var(--muted); text-decoration: none; font-weight: 500; font-size: .95rem; }
.nav-links a:hover { color: var(--primary); }

/* Theme toggle */
.theme-toggle {
  position: relative; width: 62px; height: 32px; border-radius: 999px; border: 1px solid var(--card-border);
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

/* Hero */
.hero { padding: 64px 0 36px; text-align: center; }
.badge { display: inline-block; padding: 6px 16px; border-radius: 999px; background: var(--card); border: 1px solid var(--card-border); color: var(--secondary); font-weight: 600; font-size: .82rem; letter-spacing: .04em; margin-bottom: 18px; }
.hero h1 { font-family: "Playfair Display", serif; font-size: clamp(2.2rem, 5.5vw, 3.8rem); line-height: 1.12; color: var(--primary); margin-bottom: 16px; }
.hero h1 span { background: var(--hero-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
[data-theme="dark"] .hero h1 span { background: linear-gradient(135deg, #DDAEAD, #A65F70); -webkit-background-clip: text; background-clip: text; }
.hero p { max-width: 680px; margin: 0 auto; color: var(--muted); font-size: 1.08rem; }
.stats { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; margin-top: 30px; }
.stat { background: var(--card); border: 1px solid var(--card-border); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border-radius: 16px; padding: 12px 22px; box-shadow: var(--shadow); }
.stat b { display: block; font-size: 1.15rem; color: var(--primary); }
.stat small { color: var(--muted); font-size: .78rem; }

/* Layout */
.grid { display: grid; grid-template-columns: 1.15fr .85fr; gap: 26px; padding: 26px 0 34px; align-items: start; }
.card {
  background: var(--card); border: 1px solid var(--card-border); border-radius: 24px; padding: 30px;
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px); box-shadow: var(--shadow);
}
.card:hover { transform: translateY(-3px); }
.card h2 { font-family: "Playfair Display", serif; font-size: 1.5rem; color: var(--primary); margin-bottom: 4px; }
.card .sub { color: var(--muted); font-size: .92rem; margin-bottom: 22px; }

/* Form */
.form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.field { display: flex; flex-direction: column; gap: 6px; }
.field label { font-weight: 600; font-size: .88rem; color: var(--primary); }
.field input, .field select {
  width: 100%; padding: 13px 14px; border-radius: 14px; border: 1.5px solid var(--card-border);
  background: var(--input-bg); color: var(--text); font: inherit; font-size: .98rem; outline: none;
}
.field select { appearance: none; -webkit-appearance: none; cursor: pointer;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%23A65F70' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'><polyline points='6 9 12 15 18 9'/></svg>");
  background-repeat: no-repeat; background-position: right 14px center; padding-right: 38px; }
.field input:focus, .field select:focus { border-color: var(--secondary); box-shadow: 0 0 0 4px rgba(166,95,112,.18); }
.field.invalid input, .field.invalid select { border-color: var(--danger); }
.field .hint { font-size: .76rem; color: var(--muted); }
.field .err { font-size: .78rem; color: var(--danger); min-height: 0; display: none; }
.field.invalid .err { display: block; }
.actions { display: flex; gap: 12px; margin-top: 24px; flex-wrap: wrap; }
.btn { border: none; cursor: pointer; font: inherit; font-weight: 600; border-radius: 14px; padding: 14px 26px; display: inline-flex; align-items: center; justify-content: center; gap: 10px; }
.btn-primary { background: var(--hero-grad); color: #fff; flex: 1; min-width: 180px; box-shadow: 0 10px 24px rgba(113,59,75,.35); }
.btn-primary:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(113,59,75,.45); }
.btn-primary:disabled { opacity: .8; cursor: wait; }
.btn-ghost { background: transparent; color: var(--primary); border: 1.5px solid var(--card-border); }
.btn-ghost:hover { background: var(--card); border-color: var(--secondary); transform: translateY(-2px); }
.spinner { width: 18px; height: 18px; border: 3px solid rgba(255,255,255,.4); border-top-color: #fff; border-radius: 50%; animation: spin .8s linear infinite; display: none; }
.loading .spinner { display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }

/* Result */
.result-empty { text-align: center; color: var(--muted); padding: 30px 8px; }
.result-empty .icon { width: 64px; height: 64px; margin: 0 auto 14px; border-radius: 20px; background: var(--hero-grad); display: grid; place-items: center; color: #fff; opacity: .85; }
.result-box { display: none; text-align: center; animation: pop .5s ease; }
.result-box.show { display: block; }
@keyframes pop { from { opacity: 0; transform: translateY(14px) scale(.97); } to { opacity: 1; transform: none; } }
.result-label { font-size: .85rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.result-value { font-family: "Playfair Display", serif; font-size: clamp(2.3rem, 5vw, 3.2rem); font-weight: 700; background: var(--hero-grad); -webkit-background-clip: text; background-clip: text; color: transparent; margin: 6px 0 4px; word-break: break-word; }
[data-theme="dark"] .result-value { background: linear-gradient(135deg, #DDAEAD, #A65F70); -webkit-background-clip: text; background-clip: text; }
.result-note { color: var(--muted); font-size: .85rem; margin-bottom: 18px; }
.chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; }
.chip { padding: 6px 12px; border-radius: 999px; background: var(--accent); color: #3a1f28; font-size: .78rem; font-weight: 600; }
[data-theme="dark"] .chip { background: rgba(221,174,173,.18); color: #f5e8e3; }

/* History */
.history { padding-bottom: 40px; }
.history-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.history-list { display: grid; gap: 12px; }
.history-item { display: grid; grid-template-columns: auto 1fr auto; gap: 14px; align-items: center; padding: 14px 18px; border-radius: 16px; background: var(--input-bg); border: 1px solid var(--card-border); animation: pop .4s ease; }
.history-item:hover { transform: translateX(4px); border-color: var(--secondary); }
.h-num { width: 34px; height: 34px; border-radius: 10px; background: var(--hero-grad); color: #fff; display: grid; place-items: center; font-weight: 700; font-size: .85rem; }
.h-info { font-size: .85rem; color: var(--muted); }
.h-info b { color: var(--text); display: block; font-size: .92rem; }
.h-val { font-weight: 700; color: var(--primary); font-size: 1.05rem; }
.history-empty { color: var(--muted); text-align: center; padding: 18px; }

/* Toasts */
.toasts { position: fixed; top: 80px; right: 18px; z-index: 100; display: grid; gap: 10px; width: min(360px, calc(100% - 36px)); }
.toast { display: flex; gap: 12px; align-items: flex-start; padding: 14px 16px; border-radius: 16px; background: var(--card); border: 1px solid var(--card-border); border-left: 5px solid var(--success); box-shadow: var(--shadow); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); animation: slide .4s ease; font-size: .9rem; }
.toast.error { border-left-color: var(--danger); }
.toast b { display: block; color: var(--primary); }
.toast.hide { opacity: 0; transform: translateX(30px); }
@keyframes slide { from { opacity: 0; transform: translateX(40px); } to { opacity: 1; transform: none; } }

/* Footer */
footer { border-top: 1px solid var(--card-border); background: var(--card); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); padding: 28px 0; text-align: center; color: var(--muted); font-size: .88rem; }
footer b { color: var(--primary); }
footer p + p { margin-top: 4px; }

@media (max-width: 900px) {
  .grid { grid-template-columns: 1fr; }
  .nav-links { display: none; }
}
@media (max-width: 560px) {
  .form-grid { grid-template-columns: 1fr; }
  .card { padding: 22px; border-radius: 20px; }
  .hero { padding-top: 44px; }
  .history-item { grid-template-columns: auto 1fr; }
  .h-val { grid-column: 1 / -1; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
</head>
<body>

<nav class="navbar">
  <div class="container nav-inner">
    <a class="brand" href="#top">
      <span class="brand-logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z"/></svg>
      </span>
      MediCost AI
    </a>
    <div class="nav-right">
      <div class="nav-links">
        <a href="#predict">Predict</a>
        <a href="#history">History</a>
        <a href="#about">About</a>
      </div>
      <button id="themeToggle" class="theme-toggle" type="button" aria-label="Toggle light and dark mode" title="Toggle theme">
        <span class="knob">
          <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
          <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
        </span>
      </button>
    </div>
  </div>
</nav>

<header class="hero container" id="top">
  <span class="badge">XGBOOST REGRESSION MODEL</span>
  <h1>Estimate your <span>medical insurance</span> charges</h1>
  <p>MediCost AI uses a trained XGBoost regressor to predict annual medical insurance charges from six personal and lifestyle factors &mdash; instantly and privately.</p>
  <div class="stats">
    <div class="stat"><b>XGBoost</b><small>Regressor</small></div>
    <div class="stat"><b>6</b><small>Input features</small></div>
    <div class="stat"><b>100</b><small>Boosted trees</small></div>
  </div>
</header>

<main class="container">
  <section class="grid" id="predict">
    <div class="card">
      <h2>Prediction Form</h2>
      <p class="sub">Enter the details below to estimate annual insurance charges.</p>
      <form id="form" novalidate>
        <div class="form-grid">
          <div class="field" data-field="age">
            <label for="age">Age</label>
            <input id="age" name="age" type="number" inputmode="numeric" min="18" max="100" step="1" placeholder="e.g. 35">
            <span class="hint">Whole years, 18 to 100</span>
            <span class="err"></span>
          </div>
          <div class="field" data-field="gender">
            <label for="gender">Gender</label>
            <select id="gender" name="gender">
              <option value="">Select gender</option>
              <option value="female">Female</option>
              <option value="male">Male</option>
            </select>
            <span class="hint">As recorded on the policy</span>
            <span class="err"></span>
          </div>
          <div class="field" data-field="bmi">
            <label for="bmi">BMI (Body Mass Index)</label>
            <input id="bmi" name="bmi" type="number" inputmode="decimal" min="10" max="60" step="0.01" placeholder="e.g. 27.5">
            <span class="hint">Between 10 and 60</span>
            <span class="err"></span>
          </div>
          <div class="field" data-field="children">
            <label for="children">Number of Children</label>
            <input id="children" name="children" type="number" inputmode="numeric" min="0" max="10" step="1" placeholder="e.g. 2">
            <span class="hint">Dependents covered, 0 to 10</span>
            <span class="err"></span>
          </div>
          <div class="field" data-field="smoker">
            <label for="smoker">Smoker</label>
            <select id="smoker" name="smoker">
              <option value="">Select smoking status</option>
              <option value="no">No</option>
              <option value="yes">Yes</option>
            </select>
            <span class="hint">Current smoking status</span>
            <span class="err"></span>
          </div>
          <div class="field" data-field="region">
            <label for="region">Region</label>
            <select id="region" name="region">
              <option value="">Select region</option>
              <option value="northeast">Northeast</option>
              <option value="northwest">Northwest</option>
              <option value="southeast">Southeast</option>
              <option value="southwest">Southwest</option>
            </select>
            <span class="hint">Residential region</span>
            <span class="err"></span>
          </div>
        </div>
        <div class="actions">
          <button id="predictBtn" class="btn btn-primary" type="submit">
            <span class="spinner"></span><span class="btn-text">Predict Charges</span>
          </button>
          <button id="resetBtn" class="btn btn-ghost" type="button">Reset</button>
        </div>
      </form>
    </div>

    <div class="card" id="resultCard">
      <h2>Prediction Result</h2>
      <p class="sub">Your estimate appears here.</p>
      <div id="resultEmpty" class="result-empty">
        <div class="icon">
          <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></svg>
        </div>
        Fill in the form and press <b>Predict Charges</b> to see the estimated annual cost.
      </div>
      <div id="resultBox" class="result-box">
        <div class="result-label">Estimated Annual Charges</div>
        <div id="resultValue" class="result-value">$0.00</div>
        <div class="result-note">Statistical estimate from a machine learning model, not an official quote.</div>
        <div id="resultChips" class="chips"></div>
      </div>
    </div>
  </section>

  <section class="card history" id="history">
    <div class="history-head">
      <div>
        <h2>Prediction History</h2>
        <p class="sub" style="margin-bottom:0">Predictions made during this session.</p>
      </div>
      <button id="clearHistory" class="btn btn-ghost" type="button">Clear history</button>
    </div>
    <div id="historyList" class="history-list"></div>
  </section>

  <section class="card" id="about" style="margin-bottom:40px">
    <h2>About this project</h2>
    <p class="sub" style="margin-bottom:0">
      This web app serves a pre-trained <b>XGBRegressor</b> that predicts medical insurance charges from age, gender, BMI, number of children, smoking status and region. The model is loaded as-is from a pickle file; no retraining happens in the app. Smoking status is by far the strongest factor in the model, followed by BMI and age.
    </p>
  </section>
</main>

<footer>
  <div class="container">
    <p><b>MediCost AI</b> &middot; Medical Insurance Charges Predictor</p>
    <p>Built with Flask, XGBoost and Pandas &middot; Deployed on Render</p>
    <p>Predictions are estimates for educational purposes only.</p>
  </div>
</footer>

<div id="toasts" class="toasts" aria-live="polite"></div>

<script>
(function () {
  "use strict";

  var form = document.getElementById("form");
  var btn = document.getElementById("predictBtn");
  var btnText = btn.querySelector(".btn-text");
  var resetBtn = document.getElementById("resetBtn");
  var resultEmpty = document.getElementById("resultEmpty");
  var resultBox = document.getElementById("resultBox");
  var resultValue = document.getElementById("resultValue");
  var resultChips = document.getElementById("resultChips");
  var historyList = document.getElementById("historyList");
  var clearHistoryBtn = document.getElementById("clearHistory");
  var toasts = document.getElementById("toasts");
  var themeToggle = document.getElementById("themeToggle");

  var history = [];
  try { history = JSON.parse(sessionStorage.getItem("medicost-history") || "[]"); } catch (e) { history = []; }
  if (!Array.isArray(history)) history = [];

  var LABELS = { female: "Female", male: "Male", yes: "Smoker", no: "Non-smoker",
                 northeast: "Northeast", northwest: "Northwest", southeast: "Southeast", southwest: "Southwest" };

  /* ---------- Theme ---------- */
  themeToggle.addEventListener("click", function () {
    var root = document.documentElement;
    var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("medicost-theme", next); } catch (e) {}
  });

  /* ---------- Toasts ---------- */
  function toast(title, message, type) {
    var el = document.createElement("div");
    el.className = "toast" + (type === "error" ? " error" : "");
    var box = document.createElement("div");
    var b = document.createElement("b");
    b.textContent = title;
    var span = document.createElement("span");
    span.textContent = message;
    box.appendChild(b);
    box.appendChild(span);
    el.appendChild(box);
    toasts.appendChild(el);
    setTimeout(function () {
      el.classList.add("hide");
      setTimeout(function () { if (el.parentNode) el.parentNode.removeChild(el); }, 400);
    }, 4500);
  }

  /* ---------- Validation ---------- */
  function setError(name, msg) {
    var field = form.querySelector('[data-field="' + name + '"]');
    field.classList.add("invalid");
    field.querySelector(".err").textContent = msg;
  }
  function clearErrors() {
    var fields = form.querySelectorAll(".field");
    for (var i = 0; i < fields.length; i++) {
      fields[i].classList.remove("invalid");
      fields[i].querySelector(".err").textContent = "";
    }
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
  function choiceCheck(name, label) {
    var v = form.elements[name].value;
    if (!v) { setError(name, "Please select " + label + "."); return null; }
    return v;
  }
  function validate() {
    clearErrors();
    var data = {
      age: numberCheck("age", "Age", 18, 100, true),
      gender: choiceCheck("gender", "a gender"),
      bmi: numberCheck("bmi", "BMI", 10, 60, false),
      children: numberCheck("children", "Number of children", 0, 10, true),
      smoker: choiceCheck("smoker", "smoking status"),
      region: choiceCheck("region", "a region")
    };
    for (var k in data) { if (data[k] === null) return null; }
    return data;
  }

  /* ---------- Formatting ---------- */
  function money(n) {
    return "$" + Number(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  function bmiCategory(b) {
    if (b < 18.5) return "Underweight";
    if (b < 25) return "Normal weight";
    if (b < 30) return "Overweight";
    return "Obese";
  }

  /* ---------- Result & history ---------- */
  function showResult(entry) {
    resultEmpty.style.display = "none";
    resultBox.classList.remove("show");
    void resultBox.offsetWidth;
    resultValue.textContent = money(entry.prediction);
    resultChips.innerHTML = "";
    var chips = [
      entry.age + " years",
      LABELS[entry.gender],
      "BMI " + entry.bmi + " (" + bmiCategory(entry.bmi) + ")",
      entry.children + (entry.children === 1 ? " child" : " children"),
      LABELS[entry.smoker],
      LABELS[entry.region]
    ];
    chips.forEach(function (t) {
      var c = document.createElement("span");
      c.className = "chip";
      c.textContent = t;
      resultChips.appendChild(c);
    });
    resultBox.classList.add("show");
  }

  function saveHistory() {
    try { sessionStorage.setItem("medicost-history", JSON.stringify(history)); } catch (e) {}
  }

  function renderHistory() {
    historyList.innerHTML = "";
    if (!history.length) {
      var empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No predictions yet. Your results will be listed here.";
      historyList.appendChild(empty);
      clearHistoryBtn.style.display = "none";
      return;
    }
    clearHistoryBtn.style.display = "";
    history.forEach(function (e, i) {
      var item = document.createElement("div");
      item.className = "history-item";
      var num = document.createElement("div");
      num.className = "h-num";
      num.textContent = history.length - i;
      var info = document.createElement("div");
      info.className = "h-info";
      var b = document.createElement("b");
      b.textContent = e.age + " yrs, " + LABELS[e.gender] + ", " + LABELS[e.smoker];
      var s = document.createElement("span");
      s.textContent = "BMI " + e.bmi + " \u00B7 " + e.children + " child" + (e.children === 1 ? "" : "ren") + " \u00B7 " + LABELS[e.region] + " \u00B7 " + e.time;
      info.appendChild(b);
      info.appendChild(s);
      var val = document.createElement("div");
      val.className = "h-val";
      val.textContent = money(e.prediction);
      item.appendChild(num);
      item.appendChild(info);
      item.appendChild(val);
      historyList.appendChild(item);
    });
  }

  /* ---------- Submit ---------- */
  function setLoading(on) {
    btn.disabled = on;
    btn.classList.toggle("loading", on);
    btnText.textContent = on ? "Predicting..." : "Predict Charges";
  }

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var data = validate();
    if (!data) {
      toast("Check your inputs", "Please fix the highlighted fields and try again.", "error");
      return;
    }
    setLoading(true);
    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data)
    })
      .then(function (res) {
        return res.json().catch(function () { return { success: false, error: "Unexpected server response." }; });
      })
      .then(function (out) {
        if (!out.success) {
          toast("Prediction failed", out.error || "Something went wrong.", "error");
          return;
        }
        var entry = {
          age: data.age, gender: data.gender, bmi: data.bmi, children: data.children,
          smoker: data.smoker, region: data.region, prediction: out.prediction,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
        };
        history.unshift(entry);
        if (history.length > 20) history.pop();
        saveHistory();
        showResult(entry);
        renderHistory();
        toast("Prediction ready", "Estimated annual charges: " + money(out.prediction), "success");
        if (window.innerWidth <= 900) {
          document.getElementById("resultCard").scrollIntoView({ behavior: "smooth", block: "center" });
        }
      })
      .catch(function () {
        toast("Network error", "Could not reach the server. Please try again.", "error");
      })
      .then(function () { setLoading(false); });
  });

  /* ---------- Reset / clear ---------- */
  resetBtn.addEventListener("click", function () {
    form.reset();
    clearErrors();
    resultBox.classList.remove("show");
    resultEmpty.style.display = "";
    toast("Form cleared", "You can enter new details now.", "success");
  });

  clearHistoryBtn.addEventListener("click", function () {
    history = [];
    saveHistory();
    renderHistory();
    toast("History cleared", "Session history has been removed.", "success");
  });

  form.addEventListener("input", function (ev) {
    var field = ev.target.closest(".field");
    if (field) { field.classList.remove("invalid"); }
  });

  renderHistory();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
