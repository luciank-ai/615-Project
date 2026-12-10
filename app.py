"""app.py - Interactive Streamlit Application: Hidden Markov Models in NLP.

Demonstrates:
1. Part-of-Speech (POS) Tagging (Universal 12-tag set)
2. Named Entity Recognition (NER) (CoNLL 9-state BIO scheme)
3. Dynamic Programming Trellis & Step-by-Step Backpointer Inspector (Viterbi)
4. Forward-Backward Algorithms & Posterior State Confidence (gamma_t(s))
5. Global Joint Decoding vs. Marginal Posterior Decoding Comparison
6. Model Explorer (Transition heatmaps, Initial distributions, Emission vocabulary)
7. Dynamic Training (Unsupervised Baum-Welch EM & Supervised Tag Corrections)
"""

import copy
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add current folder to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data_manager import (
    CONLL_NER_TAGS,
    SHOWCASE_EXAMPLES,
    TAG_DESCRIPTIONS,
    UNIVERSAL_POS_TAGS,
    build_sentence_emissions,
    load_model,
    tokenize,
)
from hmm_engine import (
    backward,
    baum_welch_step,
    compute_posteriors,
    forward,
    supervised_update,
    viterbi,
)

# Page configuration
st.set_page_config(
    page_title="Hidden Markov Models in NLP",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling token badges and metric cards
st.markdown(
    """
    <style>
    .token-badge {
        display: inline-block;
        background-color: #f0f2f6;
        border: 1px solid #d0d7de;
        border-radius: 6px;
        padding: 4px 8px;
        margin: 3px 4px;
        font-family: monospace;
        font-size: 14px;
    }
    .token-word {
        font-weight: 600;
        color: #1f2328;
    }
    .token-tag {
        font-size: 11px;
        font-weight: 700;
        padding: 2px 5px;
        border-radius: 4px;
        margin-left: 5px;
        color: #ffffff;
    }
    .tag-pos { background-color: #0969da; }
    .tag-ner-per { background-color: #1a7f37; }
    .tag-ner-org { background-color: #8250df; }
    .tag-ner-loc { background-color: #cf222e; }
    .tag-ner-misc { background-color: #bf8700; }
    .tag-ner-o { background-color: #656d76; }
    .conf-text {
        font-size: 10px;
        color: #57606a;
        margin-left: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_tag_badge_class(tag: str, task: str) -> str:
    if task == "pos":
        return "tag-pos"
    if "PER" in tag:
        return "tag-ner-per"
    if "ORG" in tag:
        return "tag-ner-org"
    if "LOC" in tag:
        return "tag-ner-loc"
    if "MISC" in tag:
        return "tag-ner-misc"
    return "tag-ner-o"


# ==============================================================================
# Model Initialization & Session State Management
# ==============================================================================
@st.cache_resource
def load_baseline_models() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pos_path = os.path.join(BASE_DIR, "models", "pos_model.json")
    ner_path = os.path.join(BASE_DIR, "models", "ner_model.json")
    if not os.path.exists(pos_path) or not os.path.exists(ner_path):
        st.error("Model files not found! Please run train_models.py first.")
        st.stop()
    pos_model = load_model(pos_path)
    ner_model = load_model(ner_path)
    return pos_model, ner_model


baseline_pos, baseline_ner = load_baseline_models()

if "pos_model" not in st.session_state:
    st.session_state["pos_model"] = copy.deepcopy(baseline_pos)
if "ner_model" not in st.session_state:
    st.session_state["ner_model"] = copy.deepcopy(baseline_ner)
if "pos_em_history" not in st.session_state:
    st.session_state["pos_em_history"] = []
if "ner_em_history" not in st.session_state:
    st.session_state["ner_em_history"] = []
if "pos_input_box" not in st.session_state:
    st.session_state["pos_input_box"] = SHOWCASE_EXAMPLES["pos"][0]["text"]
if "ner_input_box" not in st.session_state:
    st.session_state["ner_input_box"] = SHOWCASE_EXAMPLES["ner"][0]["text"]
if "bw_text_area_pos" not in st.session_state:
    st.session_state["bw_text_area_pos"] = (
        "The government announced substantial reforms yesterday .\n"
        "Financial analysts can forecast new market trends ."
    )
if "bw_text_area_ner" not in st.session_state:
    st.session_state["bw_text_area_ner"] = (
        "Microsoft acquired GitHub in San Francisco .\n"
        "Satya Nadella spoke at the summit in Washington ."
    )
if "corr_sent_input_pos" not in st.session_state:
    st.session_state["corr_sent_input_pos"] = "The old man the boat ."
if "corr_sent_input_ner" not in st.session_state:
    st.session_state["corr_sent_input_ner"] = SHOWCASE_EXAMPLES["ner"][0]["text"]


def _sync_example_input(select_key: str, input_key: str, examples: List[Dict[str, str]]) -> None:
    """Update the text area session state when a curated benchmark is chosen."""
    chosen = st.session_state.get(select_key)
    for ex in examples:
        if ex["title"] == chosen:
            st.session_state[input_key] = ex["text"]
            break


def _serialize_model_json(model: Dict[str, Any]) -> bytes:
    """Serialize an in-memory HMM model dict to JSON bytes for download."""
    payload = {
        "metadata": model.get("metadata", {}),
        "states": model["states"],
        "vocab": model["vocab"],
        "log_pi": model["log_pi"].tolist(),
        "log_A": model["log_A"].tolist(),
        "log_B": model["log_B"].tolist(),
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


# ==============================================================================
# Sidebar: Controls & Information
# ==============================================================================
with st.sidebar:
    st.title("⚙️ HMM NLP Studio")
    st.markdown("**Hidden Markov Models** for Sequence Tagging.")

    st.markdown("---")
    st.subheader("Model Status")
    pos_m = st.session_state["pos_model"]
    ner_m = st.session_state["ner_model"]
    st.write(f"**POS States**: {len(pos_m['states'])} | **Vocab**: {len(pos_m['vocab'])}")
    st.write(f"**NER States**: {len(ner_m['states'])} | **Vocab**: {len(ner_m['vocab'])}")

    st.markdown("---")
    st.subheader("Reset & Persistence")
    if st.button("🔄 Reset Models to Factory Defaults", key="reset_models_btn"):
        st.session_state["pos_model"] = copy.deepcopy(baseline_pos)
        st.session_state["ner_model"] = copy.deepcopy(baseline_ner)
        st.session_state["pos_em_history"] = []
        st.session_state["ner_em_history"] = []
        st.success("Models reset to baseline!")
        st.rerun()

    st.markdown("---")
    st.subheader("State Space Legend")
    selected_task_legend = st.selectbox(
        "Explore Tag Definitions",
        ["POS (Universal)", "NER (CoNLL BIO)"],
        key="sidebar_legend_select",
    )
    tags_to_show = UNIVERSAL_POS_TAGS if selected_task_legend.startswith("POS") else CONLL_NER_TAGS
    for tag in tags_to_show:
        desc = TAG_DESCRIPTIONS.get(tag, "")
        st.caption(f"**`{tag}`**: {desc}")


# ==============================================================================
# Main Navigation Tabs
# ==============================================================================
tab_pos, tab_ner, tab_explorer, tab_train = st.tabs([
    "🏷️ Part-of-Speech (POS) Tagger",
    "👤 Named Entity Recognition (NER)",
    "📊 HMM Parameter Explorer",
    "🔄 Dynamic Model Training & Adaptation",
])


# ==============================================================================
# Helper Visualization Functions
# ==============================================================================
def render_tagged_badges(tokens: List[str], path: List[int], states: List[str], confs: np.ndarray, task: str):
    """Renders interactive HTML badges for each tagged token."""
    html_badges = []
    for tok, s_idx, conf in zip(tokens, path, confs):
        tag = states[s_idx]
        badge_cls = get_tag_badge_class(tag, task)
        conf_pct = f"{conf * 100:.1f}%"
        badge = (
            f'<div class="token-badge">'
            f'<span class="token-word">{tok}</span>'
            f'<span class="token-tag {badge_cls}">{tag}</span>'
            f'<span class="conf-text">{conf_pct}</span>'
            f'</div>'
        )
        html_badges.append(badge)

    st.markdown("".join(html_badges), unsafe_allow_html=True)


def plot_trellis_heatmap(
    tokens: List[str],
    states: List[str],
    trellis: np.ndarray,
    winning_path: List[int],
    title: str = "Viterbi Dynamic Programming Trellis V[t, s]",
) -> go.Figure:
    """Plots the DP trellis table with winning path overlay and hover tooltips."""
    T, N = trellis.shape
    # Mask out -inf for color display
    valid_vals = trellis[~np.isneginf(trellis)]
    min_val = np.min(valid_vals) if len(valid_vals) > 0 else -100.0
    display_trellis = np.where(np.isneginf(trellis), min_val - 5.0, trellis)

    # Hover text
    hover_text = []
    for s_idx, state in enumerate(states):
        row = []
        for t, tok in enumerate(tokens):
            val = trellis[t, s_idx]
            val_str = "-inf" if np.isneginf(val) else f"{val:.3f}"
            is_best = "⭐ (Optimal Path)" if winning_path[t] == s_idx else ""
            txt = f"Token: '{tok}' (t={t+1})<br>State: {state}<br>Log-Prob: {val_str} {is_best}"
            row.append(txt)
        hover_text.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=display_trellis.T,
            x=[f"[{t+1}] {tok}" for t, tok in enumerate(tokens)],
            y=states,
            text=hover_text,
            hoverinfo="text",
            colorscale="Viridis",
            colorbar=dict(title="Log Prob"),
        )
    )

    # Overlay winning path points and lines
    path_y = [states[s_idx] for s_idx in winning_path]
    path_x = [f"[{t+1}] {tok}" for t, tok in enumerate(tokens)]
    fig.add_trace(
        go.Scatter(
            x=path_x,
            y=path_y,
            mode="lines+markers+text",
            line=dict(color="#ff3838", width=3, dash="solid"),
            marker=dict(size=12, color="#ff3838", symbol="diamond"),
            name="Viterbi Path",
            text=[f"⭐ {states[s]}" for s in winning_path],
            textposition="top center",
            textfont=dict(color="#ffffff", size=10),
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left"),
        xaxis_title="Observation Tokens (Time Step t)",
        yaxis_title="Hidden States",
        height=460,
        margin=dict(l=40, r=40, t=70, b=50),
        template="plotly_white",
    )
    return fig


def plot_posterior_distribution(
    tokens: List[str],
    states: List[str],
    gamma: np.ndarray,
    winning_path: List[int],
    title: str = "Posterior Marginal Probabilities γ_t(s) = P(q_t = s | O, λ)",
) -> go.Figure:
    """Plots stacked/grouped bar chart of state probabilities for each token."""
    T, N = gamma.shape
    fig = go.Figure()

    for s_idx, state in enumerate(states):
        fig.add_trace(
            go.Bar(
                name=state,
                x=[f"[{t+1}] {tok}" for t, tok in enumerate(tokens)],
                y=gamma[:, s_idx] * 100.0,
                text=[f"{gamma[t, s_idx]*100:.1f}%" if gamma[t, s_idx] > 0.05 else "" for t in range(T)],
                textposition="inside",
                hovertemplate=f"State: {state}<br>Token: %{{x}}<br>Probability: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        title=dict(text=title, x=0.0, xanchor="left"),
        xaxis_title="Observation Tokens",
        yaxis_title="Posterior Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=430,
        margin=dict(l=50, r=30, t=65, b=60),
        legend=dict(
            title_text="Hidden State",
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02,
        ),
        template="plotly_white",
    )
    return fig


# ==============================================================================
# Pipeline Execution Function
# ==============================================================================
def process_tagging_task(task: str, text: str):
    """Executes the complete HMM decoding & inference pipeline for user text."""
    model = st.session_state["pos_model"] if task == "pos" else st.session_state["ner_model"]
    tokens = tokenize(text)
    if not tokens:
        st.warning("Please enter text or select an example above.")
        return

    states = model["states"]
    vocab = model["vocab"]
    log_pi = model["log_pi"]
    log_A = model["log_A"]
    log_B = model["log_B"]

    # 1. Build emissions with morphological OOV smoothing
    emissions, obs_ids = build_sentence_emissions(
        tokens,
        vocab,
        log_B,
        states,
        task=task,
        metadata=model.get("metadata"),
    )

    # 2. Run Viterbi
    vit_res = viterbi(emissions, log_pi, log_A)
    best_path = vit_res["path"]
    best_logprob = vit_res["best_logprob"]
    trellis = vit_res["trellis"]
    backpointers = vit_res["backpointers"]
    step_details = vit_res["step_details"]

    # 3. Run Forward & Backward
    fwd_res = forward(emissions, log_pi, log_A)
    bwd_res = backward(emissions, log_pi, log_A)
    total_log_lik = fwd_res["total_log_likelihood"]
    log_alpha = fwd_res["log_alpha"]
    log_beta = bwd_res["log_beta"]

    # 4. Compute Posteriors
    post_res = compute_posteriors(log_alpha, log_beta, total_log_lik)
    gamma = post_res["gamma"]
    marginal_path = post_res["marginal_path"]
    confs = post_res["confidence"]

    # --- High Level Output ---
    st.subheader("Tagged Output")
    render_tagged_badges(tokens, best_path, states, confs, task=task)

    # Metrics Bar
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Sequence Length (T)", len(tokens))
    with col2:
        st.metric("Viterbi Joint Log-Prob", f"{best_logprob:.3f}")
    with col3:
        st.metric("Total Observation Log-Likelihood", f"{total_log_lik:.3f}")
    with col4:
        oov_count = sum(1 for oid in obs_ids if oid is None)
        st.metric("OOV Words Smoothed", oov_count)

    st.markdown("---")

    # --- Algorithmic Breakdown Tabs ---
    subtab1, subtab2, subtab3, subtab4 = st.tabs([
        "🏆 Viterbi Trellis & Optimal Path",
        "📈 Forward-Backward & Posterior Probabilities",
        "🔍 Step-by-Step DP Inspector",
        "🧮 Numerical DP Tables",
    ])

    with subtab1:
        st.plotly_chart(
            plot_trellis_heatmap(
                tokens, states, trellis, best_path,
                title=f"Viterbi Dynamic Programming Trellis V[t, s] (Optimal Joint Log-Prob = {best_logprob:.3f})"
            ),
            width="stretch",
            key=f"{task}_trellis_chart",
        )
        st.caption(
            "💡 **How to read**: The red path marks the optimal state trajectory Q* maximizing "
            "P(O, Q | λ). Hover over any cell to inspect its value and state."
        )

    with subtab2:
        st.plotly_chart(
            plot_posterior_distribution(
                tokens, states, gamma, best_path,
                title=f"Token-Level Posterior Marginal State Probabilities γ_t(s) (%)"
            ),
            width="stretch",
            key=f"{task}_posterior_chart",
        )

        st.subheader("Viterbi (Global Joint) vs. Marginal (Local Argmax) Decoding")
        diff_count = sum(1 for v, m in zip(best_path, marginal_path) if v != m)
        if diff_count > 0:
            st.info(f"⚡ Note: At {diff_count} token(s), the local argmax state differs from the global Viterbi path!")
        else:
            st.success("✅ The globally optimal Viterbi path matches the local posterior argmax at all tokens.")

        comp_data = []
        for t, (tok, v_s, m_s) in enumerate(zip(tokens, best_path, marginal_path)):
            v_tag = states[v_s]
            m_tag = states[m_s]
            is_match = "✅ Match" if v_s == m_s else "⚠️ Diverges"
            v_conf = gamma[t, v_s] * 100.0
            m_conf = gamma[t, m_s] * 100.0
            comp_data.append({
                "Token": tok,
                "Position": t + 1,
                "Viterbi Tag (Global)": v_tag,
                "Viterbi Confidence": f"{v_conf:.1f}%",
                "Marginal Argmax Tag (Local)": m_tag,
                "Marginal Confidence": f"{m_conf:.1f}%",
                "Comparison": is_match,
            })
        st.dataframe(pd.DataFrame(comp_data), width="stretch")

    with subtab3:
        st.markdown("### Interactive Token Arithmetic Inspector")
        if len(tokens) > 1:
            t_sel = st.slider(
                "Select Token Position (t)",
                min_value=1,
                max_value=len(tokens),
                value=1,
                key=f"{task}_step_slider",
            )
        else:
            t_sel = 1
            st.caption("Showing token position t = 1 (single-token input).")
        t_idx = t_sel - 1
        curr_token = tokens[t_idx]
        curr_step = step_details[t_idx]
        winning_state = states[best_path[t_idx]]

        st.markdown(f"#### Analyzing Token **[{t_sel}] `{curr_token}`** (Winning Tag: **`{winning_state}`**)")

        if t_idx == 0:
            st.info(f"**Step t=1 (Initialization)**: Calculated from initial state distribution π and emission B:")
            init_df = pd.DataFrame({
                "State": states,
                "log π_s": [f"{log_pi[i]:.3f}" for i in range(len(states))],
                "log B_s(w)": [f"{emissions[0, i]:.3f}" for i in range(len(states))],
                "V[1, s] = log π + log B": [f"{trellis[0, i]:.3f}" for i in range(len(states))],
            })
            st.dataframe(init_df, width="stretch")
        else:
            candidates = curr_step["candidates"]
            best_prev = curr_step["best_prev"]
            st.markdown(
                f"Formula: $V[t, s] = \\max_i \\big( V[t-1, i] + \\log A_{{i, s}} \\big) + \\log B_s(o_t)$"
            )
            step_rows = []
            for j, state_j in enumerate(states):
                prev_i = best_prev[j]
                prev_state_name = states[prev_i]
                v_prev = trellis[t_idx - 1, prev_i]
                log_a = log_A[prev_i, j]
                log_b = emissions[t_idx, j]
                v_curr = trellis[t_idx, j]
                step_rows.append({
                    "Target State (s_j)": state_j,
                    "Argmax Prev State (s_i*)": prev_state_name,
                    "V[t-1, i*]": f"{v_prev:.3f}",
                    "log A(i* -> j)": f"{log_a:.3f}",
                    "Transition Sum": f"{v_prev + log_a:.3f}",
                    "log B_j(token)": f"{log_b:.3f}",
                    "Total V[t, j]": f"{v_curr:.3f}",
                    "Is Winning Path?": "⭐ YES" if j == best_path[t_idx] else "No",
                })
            st.dataframe(pd.DataFrame(step_rows), width="stretch")

    with subtab4:
        st.subheader("Raw Dynamic Programming Lattices")
        view_opt = st.radio(
            "Select Matrix to View",
            ["Viterbi Lattice V[t, s]", "Forward Lattice α[t, s]", "Backward Lattice β[t, s]", "Posteriors γ[t, s]"],
            horizontal=True,
            key=f"{task}_matrix_view_radio",
        )
        cols = [f"{t+1}_{tok}" for t, tok in enumerate(tokens)]
        if "Viterbi" in view_opt:
            df = pd.DataFrame(trellis.T, index=states, columns=cols)
        elif "Forward" in view_opt:
            df = pd.DataFrame(log_alpha.T, index=states, columns=cols)
        elif "Backward" in view_opt:
            df = pd.DataFrame(log_beta.T, index=states, columns=cols)
        else:
            df = pd.DataFrame(gamma.T, index=states, columns=cols)

        st.dataframe(df, width="stretch")
        csv = df.to_csv().encode("utf-8")
        st.download_button(
            "📥 Download Matrix as CSV",
            data=csv,
            file_name=f"{task}_{view_opt.split()[0].lower()}_matrix.csv",
            mime="text/csv",
            key=f"{task}_download_matrix_btn",
        )


# ==============================================================================
# TAB 1: POS TAGGER
# ==============================================================================
with tab_pos:
    st.header("🏷️ Part-of-Speech (POS) Tagging with Hidden Markov Models")
    st.markdown(
        "Demonstrates how the **Viterbi Algorithm** resolves lexical and syntactic ambiguity "
        "by combining observation emission likelihoods with contextual transition priors."
    )

    pos_examples = SHOWCASE_EXAMPLES["pos"]
    example_titles = ["-- Select a pre-loaded ambiguity benchmark --"] + [ex["title"] for ex in pos_examples]
    selected_ex = st.selectbox(
        "Choose a Curated Ambiguity Benchmark:",
        example_titles,
        key="pos_ex_select",
        on_change=_sync_example_input,
        args=("pos_ex_select", "pos_input_box", pos_examples),
    )

    if selected_ex != example_titles[0]:
        ex_obj = next(ex for ex in pos_examples if ex["title"] == selected_ex)
        st.info(f"💡 **Pedagogical Insight**: {ex_obj['notes']}")

    pos_input = st.text_area("Input Text for POS Tagging:", height=80, key="pos_input_box")

    if st.button("🚀 Run POS HMM Tagger", key="run_pos_btn", type="primary"):
        process_tagging_task("pos", pos_input)
    elif pos_input:
        process_tagging_task("pos", pos_input)


# ==============================================================================
# TAB 2: NER TAGGER
# ==============================================================================
with tab_ner:
    st.header("👤 Named Entity Recognition (NER) with Hidden Markov Models")
    st.markdown(
        "Demonstrates entity boundary detection and classification across "
        "**Person (PER)**, **Organization (ORG)**, and **Location (LOC)** using the CoNLL BIO state space."
    )

    ner_examples = SHOWCASE_EXAMPLES["ner"]
    ner_titles = ["-- Select a pre-loaded entity ambiguity benchmark --"] + [ex["title"] for ex in ner_examples]
    selected_ner_ex = st.selectbox(
        "Choose a Curated Entity Benchmark:",
        ner_titles,
        key="ner_ex_select",
        on_change=_sync_example_input,
        args=("ner_ex_select", "ner_input_box", ner_examples),
    )

    if selected_ner_ex != ner_titles[0]:
        ex_obj = next(ex for ex in ner_examples if ex["title"] == selected_ner_ex)
        st.info(f"💡 **Pedagogical Insight**: {ex_obj['notes']}")

    ner_input = st.text_area("Input Text for Named Entity Recognition:", height=80, key="ner_input_box")

    if st.button("🚀 Run NER HMM Tagger", key="run_ner_btn", type="primary"):
        process_tagging_task("ner", ner_input)
    elif ner_input:
        process_tagging_task("ner", ner_input)


# ==============================================================================
# TAB 3: MODEL PARAMETER EXPLORER
# ==============================================================================
with tab_explorer:
    st.header("📊 HMM Model Parameter Inspector")
    st.markdown("Inspect the underlying parameters: Transition Matrix $A$, Initial Vector $\\pi$, and Emission Matrix $B$.")

    exp_task = st.radio(
        "Choose Model to Inspect:",
        ["Universal POS Tagset (12 States)", "CoNLL NER BIO (9 States)"],
        horizontal=True,
        key="explorer_model_radio",
    )
    curr_model = st.session_state["pos_model"] if "POS" in exp_task else st.session_state["ner_model"]
    states = curr_model["states"]
    log_pi = curr_model["log_pi"]
    log_A = curr_model["log_A"]
    log_B = curr_model["log_B"]
    vocab = curr_model["vocab"]

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("State Transition Matrix $A$ (Percentages)")
        prob_A = np.exp(log_A) * 100.0
        fig_A = px.imshow(
            prob_A,
            x=states,
            y=states,
            labels=dict(x="Destination State (s_{t+1})", y="Source State (s_t)", color="P(s_{t+1}|s_t) %"),
            color_continuous_scale="Viridis",
            text_auto=".1f",
        )
        fig_A.update_layout(height=450, margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig_A, width="stretch", key="explorer_A_chart")

    with col2:
        st.subheader("Initial State Distribution $\\pi$ (Percentages)")
        prob_pi = np.exp(log_pi) * 100.0
        fig_pi = px.bar(
            x=states,
            y=prob_pi,
            labels=dict(x="State", y="Initial Probability P(q_1 = s) %"),
            color=prob_pi,
            color_continuous_scale="Teal",
        )
        fig_pi.update_layout(height=450, margin=dict(l=30, r=30, t=30, b=30))
        st.plotly_chart(fig_pi, width="stretch", key="explorer_pi_chart")

    st.markdown("---")
    st.subheader("Top Emitted Words per Hidden State")
    selected_state = st.selectbox(
        "Select State to Inspect Top Vocabulary Emissions:",
        states,
        key="explorer_state_select",
    )
    s_idx = states.index(selected_state)

    # Invert vocab
    inv_vocab = {idx: w for w, idx in vocab.items()}
    state_emissions = log_B[s_idx, :]
    top_indices = np.argsort(state_emissions)[::-1][:25]
    top_words = [inv_vocab[i] for i in top_indices if i in inv_vocab]
    top_probs = [float(np.exp(state_emissions[i])) for i in top_indices if i in inv_vocab]

    top_df = pd.DataFrame({
        "Rank": range(1, len(top_words) + 1),
        "Word": top_words,
        "Emission Prob P(w | state)": [f"{p:.5f}" for p in top_probs],
        "log B(state, w)": [f"{state_emissions[i]:.3f}" for i in top_indices[:len(top_words)]],
    })
    st.dataframe(top_df, width="stretch")


# ==============================================================================
# TAB 4: MODEL TRAINING & ADAPTATION
# ==============================================================================
with tab_train:
    st.header("🔄 Dynamic Model Training & Adaptation")
    st.markdown(
        "Adapt and update HMM parameters dynamically on inputted text using either "
        "**Unsupervised Baum-Welch (EM)** or **Supervised Tag Correction Feedback**."
    )

    train_col1, train_col2 = st.columns([3, 1])
    with train_col1:
        train_task_choice = st.radio(
            "Target Model for Training:",
            ["POS Model", "NER Model"],
            horizontal=True,
            key="train_task_radio",
        )
    train_task = "pos" if "POS" in train_task_choice else "ner"
    target_model = st.session_state["pos_model"] if train_task == "pos" else st.session_state["ner_model"]

    with train_col2:
        st.download_button(
            f"📥 Export {train_task.upper()} Model (JSON)",
            data=_serialize_model_json(target_model),
            file_name=f"{train_task}_model_custom.json",
            mime="application/json",
            key=f"export_model_btn_{train_task}",
        )

    train_sub1, train_sub2 = st.tabs([
        "🔬 Unsupervised Baum-Welch (Expectation-Maximization)",
        "✍️ Supervised Tag Correction & Count Updating",
    ])

    with train_sub1:
        st.subheader("Baum-Welch Parameter Re-estimation")
        st.markdown(
            "The **Baum-Welch algorithm** uses the Forward-Backward expectations "
            "$\\gamma_t(i)$ and $\\xi_t(i, j)$ to update $A$, $B$, and $\\pi$ without requiring labelled tags. "
            "Each EM step is mathematically guaranteed to increase or maintain observation log-likelihood."
        )

        train_text_input = st.text_area(
            "Input Raw Sentences for Training (one sentence per line):",
            height=90,
            key=f"bw_text_area_{train_task}",
        )

        col_em1, col_em2 = st.columns([1, 2])
        with col_em1:
            num_iters = st.slider(
                "EM Iterations",
                min_value=1,
                max_value=10,
                value=4,
                key=f"bw_num_iters_{train_task}",
            )
            run_bw_btn = st.button(
                "🚀 Run Baum-Welch EM Iterations",
                type="primary",
                key=f"run_bw_btn_{train_task}",
            )

        if run_bw_btn:
            raw_lines = [l.strip() for l in train_text_input.strip().split("\n") if l.strip()]
            if not raw_lines:
                st.error("Please provide at least one sentence for training.")
            else:
                progress_bar = st.progress(0)
                tokenized_lines = [tokenize(line) for line in raw_lines]
                history = []
                curr_pi = target_model["log_pi"].copy()
                curr_A = target_model["log_A"].copy()
                curr_B = target_model["log_B"].copy()
                meta = target_model.get("metadata")

                for it in range(num_iters):
                    emissions_list = []
                    obs_ids_list = []
                    for line_toks in tokenized_lines:
                        em_mat, o_ids = build_sentence_emissions(
                            line_toks,
                            target_model["vocab"],
                            curr_B,
                            target_model["states"],
                            task=train_task,
                            metadata=meta,
                        )
                        emissions_list.append(em_mat)
                        obs_ids_list.append(o_ids)

                    curr_pi, curr_A, curr_B, log_lik = baum_welch_step(
                        emissions_list,
                        obs_ids_list,
                        curr_pi,
                        curr_A,
                        curr_B,
                        vocab_size=len(target_model["vocab"]),
                        pseudocount=1e-4,
                        prior_weight=500.0,
                    )
                    history.append(log_lik)
                    progress_bar.progress((it + 1) / num_iters)

                # Store updated parameters & convergence history
                target_model["log_pi"] = curr_pi
                target_model["log_A"] = curr_A
                target_model["log_B"] = curr_B
                st.session_state[f"{train_task}_em_history"] = history
                st.rerun()

        em_history = st.session_state.get(f"{train_task}_em_history", [])
        if em_history:
            st.success(
                f"Latest Baum-Welch run completed ({len(em_history)} iterations; "
                f"final log-likelihood = {em_history[-1]:.3f})."
            )
            fig_conv = go.Figure()
            fig_conv.add_trace(
                go.Scatter(
                    x=list(range(1, len(em_history) + 1)),
                    y=em_history,
                    mode="lines+markers",
                    line=dict(color="#0969da", width=3),
                    marker=dict(size=8),
                    name="Log-Likelihood log P(O | λ)",
                )
            )
            fig_conv.update_layout(
                title="Baum-Welch Log-Likelihood Convergence Curve",
                xaxis_title="EM Iteration",
                yaxis_title="Total Log-Likelihood",
                template="plotly_white",
                height=350,
            )
            st.plotly_chart(fig_conv, width="stretch", key=f"bw_conv_chart_{train_task}")

    with train_sub2:
        st.subheader("Supervised Tag Correction Feedback")
        st.markdown(
            "Enter a sentence, view predicted tags, edit any incorrect tags, "
            "and click **Incorporate Correction into Counts** to immediately update the model's MLE parameters."
        )

        corr_input = st.text_input(
            "Sentence to Correct:",
            key=f"corr_sent_input_{train_task}",
        )
        corr_tokens = tokenize(corr_input)

        if corr_tokens:
            meta = target_model.get("metadata")
            em_mat, _ = build_sentence_emissions(
                corr_tokens,
                target_model["vocab"],
                target_model["log_B"],
                target_model["states"],
                task=train_task,
                metadata=meta,
            )
            v_res = viterbi(em_mat, target_model["log_pi"], target_model["log_A"])
            pred_tags = [target_model["states"][s] for s in v_res["path"]]

            sent_hash = hashlib.md5(f"{train_task}:{corr_input}".encode("utf-8")).hexdigest()[:8]
            st.write("Edit predicted tags below:")
            cols = st.columns(min(len(corr_tokens), 6))
            edited_tags = []
            states_list = target_model["states"]
            for i, (tok, p_tag) in enumerate(zip(corr_tokens, pred_tags)):
                col = cols[i % len(cols)]
                with col:
                    tag_idx = states_list.index(p_tag) if p_tag in states_list else 0
                    new_tag = st.selectbox(
                        f"[{i+1}] {tok}",
                        states_list,
                        index=tag_idx,
                        key=f"corr_tag_{train_task}_{sent_hash}_{i}",
                    )
                    edited_tags.append(new_tag)

            weight = st.slider(
                "Correction Confidence Weight",
                min_value=1.0,
                max_value=20.0,
                value=5.0,
                key=f"corr_weight_slider_{train_task}",
            )

            if st.button("💾 Incorporate Correction into Counts", key=f"apply_corr_btn_{train_task}"):
                corr_state_indices = [states_list.index(t) for t in edited_tags]
                new_pi, new_A, new_B, new_vocab = supervised_update(
                    corr_tokens,
                    corr_state_indices,
                    target_model["vocab"],
                    target_model["log_pi"],
                    target_model["log_A"],
                    target_model["log_B"],
                    weight=weight,
                    case_sensitive=bool((meta or {}).get("case_sensitive", False)),
                )
                target_model["log_pi"] = new_pi
                target_model["log_A"] = new_A
                target_model["log_B"] = new_B
                target_model["vocab"] = new_vocab
                st.success("Successfully updated model counts! The HMM has incorporated your feedback.")
                st.rerun()
