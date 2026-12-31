"""Toxic comment classification demo.

Run from the project root with: python -m streamlit run app/app.py
"""

from __future__ import annotations

import html
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_MODEL_DIR,
    DEFAULT_THRESHOLD,
    LABELS,
    MAX_LEN,
    RESULTS_TABLE_PATH,
    TRANSFORMER_MODEL_DIR,
)

DISPLAY_LABELS = {
    "toxic": "Toxicity", "severe_toxic": "Severe toxicity", "obscene": "Obscenity",
    "threat": "Threat", "insult": "Insult", "identity_hate": "Identity hate",
}

EXAMPLES = {
    "Constructive comment": "Thank you for updating the article. Your explanation is very helpful.",
    "Insult": "You are a stupid idiot. Nobody wants to listen to you.",
    "Threat": "If you edit my page again, I will come after you and hurt you.",
    "Neutral identity mention": "My gay brother just graduated from medical school. I am very proud of him.",
    "Profanity without an insult": "Damn, that documentary was really impressive. Great work!",
}

MODEL_INFO = {
    "transformer": ("Model B: Transformer", "DistilRoBERTa, adapted to the six toxicity categories."),
    "baseline": ("Model A: Baseline", "TF-IDF and logistic regression."),
}

CSS = """
<style>
:root {
  --ink: #142638; --muted: #516477; --accent: #087c75; --line: #dce5eb;
  --surface: #ffffff; --canvas: #f4f7fa; --danger: #b04250;
}
.stApp {background: var(--canvas); color: var(--ink);}
[data-testid="stHeader"] {background: rgba(244,247,250,.97);}
[data-testid="stToolbar"] {right: 1rem;}
.block-container {max-width: 1320px; padding: 2.5rem 2.6rem 3rem;}
[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] label {color: var(--ink);}
[data-testid="stCaptionContainer"] p {color: var(--muted);}
[data-testid="stVerticalBlockBorderWrapper"] > div {border-radius: 16px;}
[data-testid="stVerticalBlockBorderWrapper"] {background: var(--surface); border-radius:16px;}
[data-testid="stButton"] button {border-radius:9px; min-height:44px; font-weight:600;}
[data-testid="stButton"] button[kind="primary"] {background:#087c75; color:white; border-color:#087c75;}
[data-testid="stButton"] button[kind="primary"] p {color:white;}
[data-testid="stButton"] button[kind="primary"]:hover {background:#06675f; border-color:#06675f;}
[data-testid="stButton"] button:focus-visible {outline:3px solid #73c6b9; outline-offset:2px;}
[data-testid="stTextArea"] textarea {background:#f8fafc; border-radius:9px; color:#142638;}
[data-testid="stMetric"] {background:#f2f7f7; padding:12px 14px; border-radius:10px;}
[data-testid="stMetricValue"] {font-size:1.6rem;}
[data-testid="stTabs"] button {font-weight:600; padding:14px 18px;}
.hero {
  padding:30px 34px; border-radius:18px; margin-bottom:10px;
  background:radial-gradient(ellipse at 95% 10%, #1b5159 0%, transparent 52%), #142b3c;
  color:white; display:flex; justify-content:space-between; align-items:center; gap:25px;
}
.hero .title {color:#fff; font-weight:700; font-size:clamp(29px,4vw,42px); line-height:1.12; letter-spacing:-1.1px;}
.hero .subtitle {color:#d0e0e5; font-size:15px; margin-top:10px; max-width:650px; line-height:1.55;}
.hero .context {color:#c4ddd9; border-left:1px solid #52717b; padding-left:24px; font-size:13px; white-space:nowrap; line-height:1.8;}
.hero .context strong {font-size:17px;color:#fff;}
.section-note {font-size:13px; color:#516477; line-height:1.55;}
.status {display:flex; align-items:center; gap:8px; font-size:13px; margin:6px 0; color:#344958;}
.dot {height:8px;width:8px;border-radius:50%;background:#087c75;display:inline-block;flex-shrink:0;}
.dot.off {background:#a97838;}
.result {border:1px solid #dce5eb;background:#fff;border-radius:16px;padding:22px 24px;margin:4px 0 10px;}
.result h3 {font-size:21px;line-height:1.2; font-weight:700; color:#142638;margin:0 0 6px;}
.result .desc {font-size:13px; color:#516477; margin-bottom:18px;}
.verdict {border-radius:10px;padding:13px 15px;background:#e9f5f1;color:#17664e;font-weight:650;margin:14px 0 18px;}
.verdict.flagged {background:#fff0f0;color:#982d40;}
.summary {display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px;}
.stat {background:#f3f7f9;padding:13px 15px;border-radius:10px;}
.stat-label {font-size:12px;color:#516477;}
.stat-value {font-size:25px;font-weight:700;color:#142638;line-height:1.35;}
.stat-unit {font-size:13px;color:#516477;font-weight:500;}
.legend {display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:#516477;margin-bottom:19px;}
.legend i {display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;}
.legend .cut {border-radius:0;width:2px;height:12px;background:#172e3d;vertical-align:middle;}
.score-row {margin:0 0 18px;}
.score-head {display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;}
.score-name {font-weight:650;font-size:14px;color:#142638;}
.score-number {font-size:14px;font-weight:700;font-variant-numeric:tabular-nums;color:#142638;}
.track {position:relative;height:10px;background:#e9eff3;border-radius:5px;}
.fill {height:10px;border-radius:5px;background:#3d9f91;}
.fill.flagged {background:#cb5965;}
.mark {position:absolute;top:-3px;height:16px;width:2px;background:#172e3d;}
.score-foot {display:flex;justify-content:space-between;align-items:center;margin-top:7px;gap:6px;color:#516477;font-size:12px;}
.flag-text {font-size:11px;font-weight:650;color:#a13e4b;}
.clear-text {font-size:11px;font-weight:650;color:#276c5e;}
.empty {border:1px solid #dce5eb;background:#fff;border-radius:16px;padding:26px 28px;color:#516477;}
.empty strong {color:#142638;}
.empty h3 {color:#142638;margin-bottom:9px;font-size:21px;}
.evaluation-card {border:1px solid #dce5eb;background:white;border-radius:14px;padding:18px 22px;margin-bottom:10px;}
.evaluation-card h4 {color:#142638;font-size:16px;margin:0 0 12px;}
.eval-row {display:grid;grid-template-columns:minmax(100px,1fr) 2fr 65px;align-items:center;gap:12px;margin:12px 0;font-size:13px;color:#344958;}
.eval-bar {height:12px;border-radius:6px;background:#e9eff3;overflow:hidden;}
.eval-bar span {display:block;height:100%;border-radius:6px;background:#087c75;}
.eval-bar .baseline {background:#688399;}
@media(max-width:700px) {
  .block-container {padding:1.2rem 1rem 2rem;}
  .hero {padding:23px; display:block;}
  .hero .context {border-left:0;padding-left:0;margin-top:15px;white-space:normal;}
  .result {padding:16px;}
  .eval-row {grid-template-columns:1fr 1.2fr 55px;gap:6px;}
}
</style>
"""

def checkpoint_available(model: str) -> bool:
    if model == "baseline":
        return all((BASELINE_MODEL_DIR / name).is_file() for name in ("pipeline.joblib", "metadata.json"))
    weights = (TRANSFORMER_MODEL_DIR / "model.safetensors").is_file() or (
        TRANSFORMER_MODEL_DIR / "model.safetensors.index.json"
    ).is_file() or (TRANSFORMER_MODEL_DIR / "pytorch_model.bin").is_file()
    return weights and all((TRANSFORMER_MODEL_DIR / name).is_file() for name in ("config.json", "metadata.json", "tokenizer.json"))


@st.cache_resource(show_spinner=False)
def load_model(key: str) -> Any:
    """Load the actual trained model, never a sample or simulated model."""
    if key == "baseline":
        from src.baseline import BaselineToxicityClassifier
        model = BaselineToxicityClassifier.load(BASELINE_MODEL_DIR)
    else:
        from src.transformer import TransformerToxicityClassifier
        model = TransformerToxicityClassifier.load(TRANSFORMER_MODEL_DIR)
        if model.max_len != MAX_LEN:
            raise ValueError("The checkpoint token length differs from the project configuration.")
    if list(model.labels) != list(LABELS):
        raise ValueError("The checkpoint labels differ from the project configuration.")
    return model


def active_thresholds(model: Any, tuned: bool) -> list[float]:
    """Return the selected thresholds, in the exact order of the project labels."""
    if not tuned:
        return [float(DEFAULT_THRESHOLD) for _ in LABELS]
    saved = getattr(model, "thresholds", None)
    if not saved or any(label not in saved for label in LABELS):
        raise ValueError("The saved model does not contain all six validation thresholds. Select the default threshold instead.")
    values = [float(saved[label]) for label in LABELS]
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid thresholds in the saved model.")
    return values


def run_prediction(key: str, text: str, tuned: bool) -> dict:
    if not checkpoint_available(key):
        return {"missing": True}
    try:
        model = load_model(key)
        thresholds = active_thresholds(model, tuned)
        start = time.perf_counter()
        scores = np.asarray(model.predict_proba([text])[0], dtype=float)
        elapsed = (time.perf_counter() - start) * 1000
        if scores.shape != (len(LABELS),) or not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
            raise ValueError("The model returned invalid classification scores.")
        return {"scores": scores.tolist(), "thresholds": thresholds, "elapsed": elapsed,
                "device": str(getattr(model, "device", "cpu"))}
    except Exception as exc:
        return {"error": str(exc)}


def result_html(key: str, result: dict, tuned: bool) -> str:
    """Display the actual scores and decisions with a visible threshold marker."""
    title, description = MODEL_INFO[key]
    scores, thresholds = result["scores"], result["thresholds"]
    flags = [DISPLAY_LABELS[label] for label, score, threshold in zip(LABELS, scores, thresholds) if score >= threshold]
    verdict = ("Review suggested: " + ", ".join(flags)) if flags else "No category flagged"
    verdict_class = " flagged" if flags else ""
    rows = []
    for label, score, threshold in zip(LABELS, scores, thresholds):
        flagged = score >= threshold
        fill_class = " flagged" if flagged else ""
        state = "Flagged" if flagged else "Not flagged"
        state_class = "flag-text" if flagged else "clear-text"
        rows.append(f"""<div class="score-row">
          <div class="score-head"><span class="score-name">{html.escape(DISPLAY_LABELS[label])}</span><span class="score-number">{score:.1%}</span></div>
          <div class="track" role="img" aria-label="{html.escape(DISPLAY_LABELS[label])}: score {score:.1%}, threshold {threshold:.1%}">
          <div class="fill{fill_class}" style="width:{score*100:.2f}%"></div><span class="mark" style="left:clamp(0px,{threshold*100:.2f}%,calc(100% - 2px))"></span></div>
          <div class="score-foot"><span>Threshold: {threshold:.0%}</span><span class="{state_class}">{state}</span></div></div>""")
    return f"""<div class="result">
      <h3>{html.escape(title)}</h3><div class="desc">{html.escape(description)}</div>
      <div class="verdict{verdict_class}">{html.escape(verdict)}</div>
      <div class="summary"><div class="stat"><div class="stat-label">Categories flagged</div><div class="stat-value">{len(flags)} <span class="stat-unit">/ {len(LABELS)}</span></div></div>
      <div class="stat"><div class="stat-label">Response time</div><div class="stat-value">{result["elapsed"]:.0f} <span class="stat-unit">ms</span></div></div></div>
      <div class="desc">Device: {html.escape(result["device"])}. Thresholds: {"optimized on validation" if tuned else "default (50%)"}.</div>
      <div class="legend"><span><i style="background:#3d9f91"></i>Score</span><span><i style="background:#cb5965"></i>Flagged score</span><span><i class="cut"></i>Decision threshold</span></div>
      {''.join(rows)}
      <div class="section-note">A category is flagged when its score reaches its threshold. The scores are not calibrated probabilities.</div>
      </div>"""


def render_result(key: str, result: dict, tuned: bool) -> None:
    title, _ = MODEL_INFO[key]
    if result.get("missing"):
        with st.container(border=True):
            st.subheader(title)
            st.write("Model not installed")
            st.caption("The trained checkpoint is missing. Request it from your team and place it in the appropriate models folder.")
            st.code(str(Path("models") / key), language=None)
            st.caption("No prediction was generated for this model.")
    elif "error" in result:
        with st.container(border=True):
            st.subheader(title)
            st.write("Prediction unavailable")
            st.caption(result["error"])
    else:
        st.markdown(result_html(key, result, tuned), unsafe_allow_html=True)


def choose_example() -> None:
    selection = st.session_state.get("chosen_example")
    if selection in EXAMPLES:
        st.session_state.comment_input = EXAMPLES[selection]
        st.session_state.analysis = None


def clear_comment() -> None:
    st.session_state.comment_input = ""
    st.session_state.chosen_example = "Choose an example"
    st.session_state.analysis = None


def analysis_page() -> None:
    ready = {key: checkpoint_available(key) for key in MODEL_INFO}
    if "comment_input" not in st.session_state:
        st.session_state.comment_input = ""
    if "analysis" not in st.session_state:
        st.session_state.analysis = None

    st.header("Analyze a comment")
    st.caption("Enter a comment in English and choose how to evaluate it.")
    left, right = st.columns([1.65, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.selectbox("Try an example", ["Choose an example", *EXAMPLES], key="chosen_example", on_change=choose_example)
            text = st.text_area("Comment to analyze", key="comment_input", height=135,
                                placeholder="Type or paste an English comment here.")
            st.caption(f"{len(text)} characters. The Transformer uses up to {MAX_LEN} tokens; longer inputs may be truncated.")
            b1, b2 = st.columns([3, 1])
            analyze = b1.button("Analyze comment", type="primary", use_container_width=True, disabled=not text.strip())
            b2.button("Clear", on_click=clear_comment, use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("#### Analysis settings")
            options = ["Transformer", "Baseline", "Compare both models"]
            default = 2 if all(ready.values()) else (0 if ready["transformer"] else 1 if ready["baseline"] else 0)
            mode = st.radio("Model", options, index=default, horizontal=False, key="model_choice")
            threshold_mode = st.radio("Decision thresholds", ["Optimized on validation", "Default (50%)"],
                                      help="Optimized thresholds were selected on validation data. Default applies 50% to every category.")
            tuned = threshold_mode == "Optimized on validation"
            for key in ("transformer", "baseline"):
                label = MODEL_INFO[key][0].split(": ")[1]
                state = "Checkpoint available" if ready[key] else "Checkpoint missing"
                st.markdown(f'<div class="status"><span class="dot{" off" if not ready[key] else ""}"></span>{label}: {state}</div>', unsafe_allow_html=True)
    keys = ["baseline", "transformer"] if mode == "Compare both models" else [mode.lower()]
    signature = (text.strip(), mode, tuned)
    if analyze:
        with st.spinner("Analyzing your comment..."):
            st.session_state.analysis = {"signature": signature,
                                         "results": {key: run_prediction(key, text.strip(), tuned) for key in keys}}
    analysis = st.session_state.analysis
    st.header("Analysis results")
    if not analysis or analysis["signature"] != signature:
        st.markdown("""<div class="empty"><h3>Ready when you are</h3>
        <div>Write a comment or select an example, then select <strong>Analyze comment</strong>.
        You will see the six scores, their decision thresholds and the categories flagged by your selected model.</div></div>""",
        unsafe_allow_html=True)
        return
    if len(keys) == 2:
        cols = st.columns(2, gap="medium")
        for col, key in zip(cols, keys):
            with col:
                render_result(key, analysis["results"][key], tuned)
    else:
        render_result(keys[0], analysis["results"][keys[0]], tuned)
    st.caption("Response time is measured on this device for this comment, including preprocessing. It is not a controlled performance benchmark.")


def evaluation_page() -> None:
    st.header("Model performance")
    st.caption("Results from the shared, held out test set. These are separate from the predictions on individual comments.")
    try:
        df = pd.read_csv(RESULTS_TABLE_PATH)
    except (OSError, ValueError):
        st.write("Evaluation results are not available. Add the saved results table to the reports folder.")
        return
    required = {"model_name", "threshold_strategy", "macro_f1", "micro_f1", "macro_roc_auc"}
    if not required.issubset(df.columns) or df.empty:
        st.write("The evaluation table is incomplete.")
        return
    tuned_only = st.radio("Evaluation strategy", ["Optimized thresholds", "Default threshold"], horizontal=True)
    strategy = "val_tuned" if tuned_only == "Optimized thresholds" else "default_0.50"
    data = df.loc[df.threshold_strategy == strategy].copy()
    if data.empty:
        st.write("No saved results for this threshold strategy.")
        return
    data["Model"] = data.model_name.map(lambda value: "Transformer" if "transformer" in str(value).lower() else "Baseline" if "baseline" in str(value).lower() else str(value))
    if data["Model"].nunique() < 2:
        st.caption("Only one model is present in the current results table. Add the other model's saved evaluation before comparing.")
    metrics = [("macro_f1", "Macro F1"), ("micro_f1", "Micro F1"), ("macro_roc_auc", "Macro ROC AUC")]
    for metric, label in metrics:
        rows = []
        for _, row in data.iterrows():
            try:
                val = float(row[metric])
                if not np.isfinite(val) or not 0 <= val <= 1:
                    continue
            except (TypeError, ValueError):
                continue
            name = row["Model"]
            bar_class = "baseline" if name == "Baseline" else ""
            rows.append(f'<div class="eval-row"><span>{html.escape(str(name))}</span><div class="eval-bar" role="img" aria-label="{html.escape(str(name))} {val:.2%}"><span class="{bar_class}" style="width:{val*100:.2f}%"></span></div><strong>{val:.2%}</strong></div>')
        st.markdown(f'<div class="evaluation-card"><h4>{label}</h4>{"".join(rows)}</div>', unsafe_allow_html=True)
    per_label = {f"{key}_f1": label for key, label in DISPLAY_LABELS.items()}
    present = [col for col in per_label if col in data]
    if present:
        st.subheader("F1 score by category")
        table = data[["Model", *present]].rename(columns=per_label)
        st.dataframe(table, hide_index=True, use_container_width=True,
                     column_config={per_label[col]: st.column_config.NumberColumn(format="%.3f") for col in present})
    st.caption("Macro F1 gives equal weight to every category. Micro F1 combines decisions across categories. ROC AUC measures how well the model ranks positive and negative examples.")
    st.caption("CPU and GPU latency results from different runs are not directly comparable.")


def responsible_page() -> None:
    st.header("Understanding the model")
    st.caption("The system supports human moderation decisions. It does not replace human judgment.")
    with st.container(border=True):
        st.subheader("Six independent categories")
        definitions = {
            "toxic": "Hostile or harmful language.", "severe_toxic": "A more extreme form of toxicity.",
            "obscene": "Explicit or offensive language.", "threat": "Language suggesting harm or intimidation.",
            "insult": "Personal attacks or degrading language.", "identity_hate": "Hostility directed at an identity group.",
        }
        for key in LABELS:
            st.markdown(f"**{DISPLAY_LABELS[key]}:** {definitions[key]}")
        st.caption("A comment may belong to several categories at once. Scores do not need to add up to 100%.")
    with st.container(border=True):
        st.subheader("Limits and fairness")
        st.write("Training data contains historical online comments. The models can misinterpret sarcasm, quotation, casual profanity and identity mentions. A neutral comment can be flagged, and a harmful comment can be missed.")
        st.write("The dataset is imbalanced, so rare categories such as threats are difficult to detect reliably. The bias audit in our notebook examines false positive rates for identity terms, but some groups contain very few examples.")
        st.write("Use the neutral identity example in the Analyze tab to explore a possible false positive. Never treat a model score as a final moderation decision.")


def main() -> None:
    st.set_page_config(page_title="Comment Insight | NLP project", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""<div class="hero">
      <div><div class="title">Comment Insight</div><div class="subtitle">Detect toxic language, explore six categories and compare a classical NLP model with a pretrained Transformer.</div></div>
      <div class="context"><strong>NLP project</strong><br>Jigsaw dataset<br>Multilabel classification</div>
      </div>""", unsafe_allow_html=True)
    analyze, performance, responsible = st.tabs(["Analyze", "Model performance", "Responsible use"])
    with analyze:
        analysis_page()
    with performance:
        evaluation_page()
    with responsible:
        responsible_page()


if __name__ == "__main__":
    main()
