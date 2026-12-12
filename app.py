import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Optional ML imports (taaki missing libraries par bhi UI preview bina crash ke chale)
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import tokenizer_from_json
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# ==========================================
# PAGE CONFIG & BENCHMARK METADATA
# ==========================================
st.set_page_config(
    page_title="THE CVE DESK",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODELS_DIR = Path("models")
GRU_MAX_LEN = 128

BENCHMARKS = {
    "CySecBERT": {"acc": "83.79%", "prec": "78.46%", "rec": "76.47%", "f1": "77.30%", "family": "Transformer"},
    "Linear SVM": {"acc": "83.71%", "prec": "78.58%", "rec": "76.17%", "f1": "77.14%", "family": "Classical ML"},
    "Logistic Regression": {"acc": "83.58%", "prec": "78.77%", "rec": "75.79%", "f1": "77.08%", "family": "Classical ML"},
    "DistilBERT": {"acc": "83.11%", "prec": "77.27%", "rec": "75.33%", "f1": "76.18%", "family": "Transformer"},
    "GRU": {"acc": "80.58%", "prec": "74.75%", "rec": "72.16%", "f1": "73.07%", "family": "Deep Learning"},
}

CWE_NAMES = {
    "CWE-79": "Improper Neutralization of Input During Web Page Generation (XSS)",
    "CWE-89": "SQL Injection",
    "CWE-787": "Out-of-bounds Write",
    "CWE-20": "Improper Input Validation",
    "CWE-125": "Out-of-bounds Read",
    "CWE-78": "OS Command Injection",
    "CWE-416": "Use After Free",
    "CWE-22": "Improper Limitation of a Pathname (Path Traversal)",
    "CWE-352": "Cross-Site Request Forgery (CSRF)",
    "CWE-434": "Unrestricted Upload of File with Dangerous Type",
    "CWE-119": "Improper Restriction of Operations within Memory Buffer",
    "CWE-200": "Exposure of Sensitive Information to an Unauthorized Actor",
    "CWE-287": "Improper Authentication",
    "CWE-476": "NULL Pointer Dereference",
    "CWE-502": "Deserialization of Untrusted Data",
    "CWE-862": "Missing Authorization",
    "CWE-190": "Integer Overflow or Wraparound",
    "CWE-798": "Use of Hard-coded Credentials",
    "CWE-94": "Improper Control of Generation of Code (Code Injection)",
    "CWE-362": "Concurrent Execution using Shared Resource (Race Condition)",
    "CWE-269": "Improper Privilege Management",
    "CWE-918": "Server-Side Request Forgery (SSRF)",
    "CWE-77": "Command Injection",
    "CWE-400": "Uncontrolled Resource Consumption",
    "CWE-611": "Improper Restriction of XML External Entity Reference (XXE)",
    "CWE-863": "Incorrect Authorization",
    "CWE-276": "Incorrect Default Permissions",
    "CWE-306": "Missing Authentication for Critical Function",
    "CWE-522": "Insufficiently Protected Credentials",
    "CWE-732": "Incorrect Permission Assignment for Critical Resource",
}

DEMO_SAMPLES = [
    "SQL injection vulnerability in login.php in WebApp 2.4 allows remote attackers to execute arbitrary SQL commands via the username parameter.",
    "Improper neutralization of input during web page generation in the comment module allows remote attackers to inject arbitrary web script or HTML via a crafted payload.",
    "A heap-based buffer overflow in the image parser allows remote attackers to cause a denial of service or execute arbitrary code via a crafted PNG file.",
    "Directory traversal vulnerability in download.php allows remote attackers to read arbitrary files via a .. (dot dot) sequence in the file parameter.",
]


# ==========================================
# CUSTOM CSS (DARK RESEARCH DESK THEME)
# ==========================================
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b0e17;
            color: #e2e8f0;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(11, 14, 23, 0.85);
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
        }

        /* Header row */
        .desk-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 1.4rem;
            gap: 1rem;
        }
        .desk-title {
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #ffffff;
            margin: 0;
            line-height: 1.1;
        }
        .desk-subtitle {
            color: #8b95a8;
            font-size: 0.98rem;
            margin-top: 0.55rem;
        }
        .model-pill {
            background-color: #102030;
            border: 1px solid #264d6e;
            color: #5cc8ff;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
            margin-top: 0.35rem;
        }

        /* Control bar outer container */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #0e1320;
            border: 1px solid #232c40 !important;
            border-radius: 12px !important;
            padding: 12px 14px !important;
        }

        /* Input & Selectbox styling */
        div[data-testid="stTextInput"] input {
            background-color: #141a2b !important;
            border: 1px solid #2a3449 !important;
            color: #f1f5f9 !important;
            border-radius: 8px !important;
            height: 44px !important;
            font-size: 0.95rem !important;
        }
        div[data-testid="stTextInput"] input:focus {
            border-color: #47c1f5 !important;
            box-shadow: 0 0 0 1px #47c1f5 !important;
        }
        div[data-testid="stSelectbox"] > div > div {
            background-color: #141a2b !important;
            border: 1px solid #2a3449 !important;
            color: #f1f5f9 !important;
            border-radius: 8px !important;
            min-height: 44px !important;
        }

        /* Primary button (Sky blue) */
        button[kind="primary"] {
            background-color: #4cc3ff !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            height: 44px !important;
            font-weight: 600 !important;
            font-size: 0.94rem !important;
        }
        button[kind="primary"]:hover {
            background-color: #35b5f7 !important;
            color: #ffffff !important;
        }

        /* Secondary button (Dark outline) */
        button[kind="secondary"] {
            background-color: #111625 !important;
            color: #e2e8f0 !important;
            border: 1px solid #2a3449 !important;
            border-radius: 8px !important;
            height: 44px !important;
            font-weight: 500 !important;
            font-size: 0.94rem !important;
        }
        button[kind="secondary"]:hover {
            border-color: #4cc3ff !important;
            color: #ffffff !important;
        }

        /* Dark info cards */
        .desk-card {
            background-color: #111625;
            border: 1px solid #222a3e;
            border-radius: 14px;
            padding: 26px 28px;
            min-height: 195px;
        }
        .desk-card h3 {
            color: #ffffff;
            font-size: 1.45rem;
            font-weight: 700;
            margin-top: 0;
            margin-bottom: 0.9rem;
        }
        .desk-card p {
            color: #9aa5b8;
            font-size: 0.94rem;
            line-height: 1.7;
            margin: 0;
        }
        .code-pill {
            background-color: #162336;
            color: #4ade80;
            padding: 2px 8px;
            border-radius: 5px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.84rem;
            margin: 0 2px;
        }

        /* Result metric & model cards */
        .verdict-card {
            background-color: #111625;
            border: 1px solid #222a3e;
            border-radius: 12px;
            padding: 18px 20px;
            min-height: 118px;
        }
        .verdict-label {
            color: #8b95a8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 6px;
        }
        .verdict-value {
            color: #ffffff;
            font-size: 1.55rem;
            font-weight: 700;
        }
        .verdict-sub {
            color: #4cc3ff;
            font-size: 0.85rem;
            margin-top: 4px;
        }

        .model-card {
            background-color: #111625;
            border: 1px solid #222a3e;
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }
        .model-card-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            gap: 8px;
        }
        .model-name {
            color: #ffffff;
            font-weight: 700;
            font-size: 1.05rem;
        }
        .model-tag {
            background-color: #172033;
            color: #94a3b8;
            border: 1px solid #28354d;
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 0.75rem;
        }
        .cwe-pred {
            color: #4ade80;
            font-family: ui-monospace, monospace;
            font-size: 1.25rem;
            font-weight: 700;
        }
        .bar-bg {
            background-color: #1a2235;
            border-radius: 999px;
            height: 8px;
            width: 100%;
            overflow: hidden;
            margin: 8px 0 10px 0;
        }
        .bar-fill {
            background: linear-gradient(90deg, #38bdf8, #4ade80);
            height: 100%;
            border-radius: 999px;
        }
        .top3-row {
            color: #94a3b8;
            font-size: 0.82rem;
            line-height: 1.5;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# HELPER FUNCTIONS & MODEL LOADING
# ==========================================
def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def get_top_k(probs: np.ndarray, id2label: dict, k: int = 3):
    top_idx = np.argsort(probs)[::-1][:k]
    return [
        {"cwe": id2label.get(str(int(i)), f"Class-{i}"), "conf": float(probs[i]) * 100.0}
        for i in top_idx
    ]


@st.cache_resource(show_spinner=False)
def load_all_models():
    """Startup par available models ko ek baar RAM mein load karta hai."""
    loaded = {}
    status = {}
    id2label = {}

    label_path = MODELS_DIR / "id2label.json"
    if label_path.exists():
        with open(label_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
            id2label = {str(k): v for k, v in raw.items()}

    # 1. TF-IDF + Classical ML (Linear SVM & Logistic Regression)
    tfidf_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    tfidf = joblib.load(tfidf_path) if (JOBLIB_AVAILABLE and tfidf_path.exists()) else None

    for name, fname in [
        ("Linear SVM", "linear_svm.joblib"),
        ("Logistic Regression", "logreg.joblib"),
    ]:
        fpath = MODELS_DIR / fname
        if JOBLIB_AVAILABLE and tfidf is not None and fpath.exists():
            loaded[name] = {"model": joblib.load(fpath), "vectorizer": tfidf}
            status[name] = "Ready"
        else:
            status[name] = "Missing files" if JOBLIB_AVAILABLE else "Install joblib/scikit-learn"

    # 2. Transformers (CySecBERT & DistilBERT)
    device = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
    for name, folder in [("CySecBERT", "cysecbert"), ("DistilBERT", "distilbert")]:
        mdir = MODELS_DIR / folder
        if TORCH_AVAILABLE and mdir.exists() and (mdir / "config.json").exists():
            tok = AutoTokenizer.from_pretrained(mdir)
            mdl = AutoModelForSequenceClassification.from_pretrained(mdir).to(device)
            mdl.eval()
            loaded[name] = {"model": mdl, "tokenizer": tok, "device": device}
            status[name] = f"Ready ({device.upper()})"
        else:
            status[name] = "Missing files" if TORCH_AVAILABLE else "Install torch/transformers"

    # 3. GRU (Keras .keras or .h5)
    gru_path = MODELS_DIR / "gru_model.keras"
    if not gru_path.exists():
        gru_path = MODELS_DIR / "gru_model.h5"
    gru_tok_path = MODELS_DIR / "gru_tokenizer.json"

    if TF_AVAILABLE and gru_path.exists() and gru_tok_path.exists():
        gru_model = tf.keras.models.load_model(gru_path)
        with open(gru_tok_path, "r", encoding="utf-8") as f:
            gru_tok = tokenizer_from_json(f.read())
        loaded["GRU"] = {"model": gru_model, "tokenizer": gru_tok}
        status["GRU"] = "Ready"
    else:
        status["GRU"] = "Missing files" if TF_AVAILABLE else "Install tensorflow"

    return loaded, status, id2label


def predict_single_model(name: str, bundle: dict, text: str, id2label: dict):
    t0 = time.perf_counter()

    if name in ("Linear SVM", "Logistic Regression"):
        X = bundle["vectorizer"].transform([text])
        mdl = bundle["model"]
        if hasattr(mdl, "predict_proba"):
            probs = mdl.predict_proba(X)[0]
        else:
            scores = mdl.decision_function(X)[0]
            probs = softmax(np.asarray(scores, dtype=np.float64))

    elif name in ("CySecBERT", "DistilBERT"):
        tok = bundle["tokenizer"]
        mdl = bundle["model"]
        device = bundle["device"]
        enc = tok(text, return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.no_grad():
            logits = mdl(**enc).logits[0].cpu().numpy()
        probs = softmax(logits)

    elif name == "GRU":
        seq = bundle["tokenizer"].texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=GRU_MAX_LEN, padding="post", truncating="post")
        probs = bundle["model"].predict(padded, verbose=0)[0]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    top3 = get_top_k(probs, id2label, k=3)
    return {
        "model": name,
        "cwe": top3[0]["cwe"],
        "confidence": top3[0]["conf"],
        "top3": top3,
        "latency_ms": elapsed_ms,
        "mode": "Live",
    }


def preview_fallback_predictions(text: str, selected_models: list):
    """Sirf UI preview ke liye jab models/ folder abhi empty ho."""
    lower = text.lower()
    if any(k in lower for k in ["sql", "query", "select", "database"]):
        primary, alt1, alt2 = "CWE-89", "CWE-20", "CWE-79"
    elif any(k in lower for k in ["xss", "script", "html", "web page"]):
        primary, alt1, alt2 = "CWE-79", "CWE-20", "CWE-352"
    elif any(k in lower for k in ["overflow", "heap", "buffer", "memory", "stack"]):
        primary, alt1, alt2 = "CWE-787", "CWE-119", "CWE-125"
    elif any(k in lower for k in ["path", "directory", "traversal", ".."]):
        primary, alt1, alt2 = "CWE-22", "CWE-20", "CWE-434"
    elif any(k in lower for k in ["csrf", "cross-site request", "forged"]):
        primary, alt1, alt2 = "CWE-352", "CWE-79", "CWE-862"
    elif any(k in lower for k in ["command", "shell", "exec", "os command"]):
        primary, alt1, alt2 = "CWE-78", "CWE-77", "CWE-94"
    else:
        primary, alt1, alt2 = "CWE-20", "CWE-200", "CWE-287"

    mock_profiles = {
        "CySecBERT": (primary, 91.4, 84.2),
        "Linear SVM": (primary, 87.8, 3.1),
        "Logistic Regression": (primary, 86.2, 2.4),
        "DistilBERT": (primary, 84.9, 51.6),
        "GRU": (alt1 if "buffer" in lower else primary, 76.5, 19.8),
    }

    results = []
    for m in selected_models:
        pred_cwe, conf, lat = mock_profiles[m]
        rem = 100.0 - conf
        second = alt1 if pred_cwe == primary else primary
        results.append(
            {
                "model": m,
                "cwe": pred_cwe,
                "confidence": conf,
                "top3": [
                    {"cwe": pred_cwe, "conf": conf},
                    {"cwe": second, "conf": round(rem * 0.65, 2)},
                    {"cwe": alt2, "conf": round(rem * 0.35, 2)},
                ],
                "latency_ms": lat,
                "mode": "Preview",
            }
        )
    return results


# ==========================================
# SESSION STATE & CALLBACKS
# ==========================================
if "cve_input" not in st.session_state:
    st.session_state.cve_input = ""
if "demo_idx" not in st.session_state:
    st.session_state.demo_idx = 0
if "results" not in st.session_state:
    st.session_state.results = None
if "last_query" not in st.session_state:
    st.session_state.last_query = ""


def load_demo_sample():
    idx = st.session_state.demo_idx % len(DEMO_SAMPLES)
    st.session_state.cve_input = DEMO_SAMPLES[idx]
    st.session_state.demo_idx += 1
    st.session_state.trigger_run = True


loaded_models, model_status, id2label = load_all_models()
live_count = len(loaded_models)


# ==========================================
# TOP HEADER (TITLE + RIGHT PILL BADGE)
# ==========================================
badge_text = (
    f"Models Ready: {live_count}/5 • 30 CWEs"
    if live_count > 0
    else "UI Preview Mode • 5 Models"
)

st.markdown(
    f"""
    <div class="desk-header">
        <div>
            <h1 class="desk-title">THE CVE DESK</h1>
            <div class="desk-subtitle">Multi-Model CVE-to-CWE Vulnerability Intelligence &amp; Consensus Engine</div>
        </div>
        <div class="model-pill">{badge_text}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# CONTROL BAR (INPUT + DROPDOWN + 2 BUTTONS)
# ==========================================
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([5.2, 1.8, 1.5, 1.5], gap="small")

    with c1:
        st.text_input(
            "CVE Description",
            key="cve_input",
            placeholder="Paste a CVE description (e.g., SQL injection in login.php allows remote attackers...)",
            label_visibility="collapsed",
        )
    with c2:
        scope = st.selectbox(
            "Model Scope",
            ["All 5 Models", "Transformers Only", "Classical ML", "CySecBERT Only"],
            label_visibility="collapsed",
        )
    with c3:
        run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)
    with c4:
        st.button("Demo: CVE", type="secondary", use_container_width=True, on_click=load_demo_sample)


SCOPE_MAP = {
    "All 5 Models": ["CySecBERT", "Linear SVM", "Logistic Regression", "DistilBERT", "GRU"],
    "Transformers Only": ["CySecBERT", "DistilBERT"],
    "Classical ML": ["Linear SVM", "Logistic Regression"],
    "CySecBERT Only": ["CySecBERT"],
}
selected_models = SCOPE_MAP[scope]


# ==========================================
# RUN INFERENCE ON CLICK OR DEMO
# ==========================================
should_run = run_clicked or st.session_state.pop("trigger_run", False)

if should_run:
    clean_text = st.session_state.cve_input.strip()
    if not clean_text:
        st.warning("Please enter a CVE description or click 'Demo: CVE' to test.")
    else:
        st.session_state.last_query = clean_text
        if live_count > 0 and id2label:
            live_results = []
            with st.spinner("Running multi-model inference..."):
                for m_name in selected_models:
                    if m_name in loaded_models:
                        live_results.append(
                            predict_single_model(m_name, loaded_models[m_name], clean_text, id2label)
                        )
            if live_results:
                st.session_state.results = live_results
            else:
                st.warning("Selected scope has no exported models yet. Showing Preview Mode instead.")
                st.session_state.results = preview_fallback_predictions(clean_text, selected_models)
        else:
            st.session_state.results = preview_fallback_predictions(clean_text, selected_models)


# ==========================================
# LANDING CARDS (MATCHING SCREENSHOT)
# ==========================================
if not st.session_state.results:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        st.markdown(
            """
            <div class="desk-card">
                <h3>Multi-Model Classification Workflow</h3>
                <p>
                    Enter any vulnerability description covering weakness patterns such as
                    <span class="code-pill">CWE-79</span>,
                    <span class="code-pill">CWE-89</span>,
                    <span class="code-pill">CWE-787</span>, or
                    <span class="code-pill">CWE-20</span>.
                    CySecBERT, DistilBERT, Linear SVM, Logistic Regression, and GRU analyze the text
                    in parallel, normalize confidence probabilities, and produce a consensus CWE verdict.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="desk-card">
                <h3>Research &amp; Benchmark Disclaimer</h3>
                <p>
                    The CVE Desk is an AI-assisted vulnerability classification and academic research tool
                    trained on 167,045 cleaned CVE descriptions across 30 CWE classes. Predictions reflect
                    statistical patterns and do not replace manual security triage or expert auditing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================
# RESULTS DASHBOARD VIEW
# ==========================================
else:
    results = st.session_state.results
    is_preview = results[0]["mode"] == "Preview"

    if is_preview:
        st.info(
            "UI Preview Mode active hai kyunki `models/` folder mein exported model files nahi mili. "
            "Real predictions ke liye `export_from_colab.py` use karke apne trained models `models/` mein rakhein."
        )

    votes = Counter(r["cwe"] for r in results)
    consensus_cwe, vote_count = votes.most_common(1)[0]
    best_model_res = next((r for r in results if r["model"] == "CySecBERT"), results[0])
    total_ms = sum(r["latency_ms"] for r in results)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Top Verdict Row
    v1, v2, v3 = st.columns(3, gap="medium")
    with v1:
        st.markdown(
            f"""
            <div class="verdict-card">
                <div class="verdict-label">Consensus CWE Verdict</div>
                <div class="verdict-value">{consensus_cwe}</div>
                <div class="verdict-sub">{CWE_NAMES.get(consensus_cwe, 'Predicted Weakness Class')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with v2:
        st.markdown(
            f"""
            <div class="verdict-card">
                <div class="verdict-label">Model Agreement</div>
                <div class="verdict-value">{vote_count} / {len(results)} Models</div>
                <div class="verdict-sub">Top Benchmark ({best_model_res['model']}): {best_model_res['cwe']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with v3:
        st.markdown(
            f"""
            <div class="verdict-card">
                <div class="verdict-label">Total Inference Latency</div>
                <div class="verdict-value">{total_ms:.1f} ms</div>
                <div class="verdict-sub">Evaluated across {len(results)} active pipeline(s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Model-by-Model Prediction Cards (2 columns grid)
    cols = st.columns(2, gap="medium")
    for idx, res in enumerate(results):
        bench = BENCHMARKS[res["model"]]
        top3_str = " &nbsp;|&nbsp; ".join(
            f"<b>{item['cwe']}</b> ({item['conf']:.1f}%)" for item in res["top3"]
        )
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="model-card">
                    <div class="model-card-top">
                        <span class="model-name">{res['model']}</span>
                        <span class="model-tag">{bench['family']} • Test F1: {bench['f1']}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:baseline;">
                        <span class="cwe-pred">{res['cwe']}</span>
                        <span style="color:#e2e8f0; font-weight:600;">{res['confidence']:.1f}% confidence</span>
                    </div>
                    <div class="bar-bg">
                        <div class="bar-fill" style="width:{min(res['confidence'], 100):.1f}%;"></div>
                    </div>
                    <div class="top3-row">Top-3: {top3_str} &nbsp;•&nbsp; {res['latency_ms']:.1f} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Compact Comparison Table + Model Status
    with st.expander("Side-by-Side Comparison Table & Model Load Status", expanded=False):
        df = pd.DataFrame(
            [
                {
                    "Model": r["model"],
                    "Predicted CWE": r["cwe"],
                    "Confidence (%)": round(r["confidence"], 2),
                    "Latency (ms)": round(r["latency_ms"], 1),
                    "Test Accuracy": BENCHMARKS[r["model"]]["acc"],
                    "Test Macro F1": BENCHMARKS[r["model"]]["f1"],
                    "Loader Status": model_status.get(r["model"], "N/A"),
                }
                for r in results
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    if st.button("Reset / Back to Overview", type="secondary"):
        st.session_state.results = None
        st.rerun()
