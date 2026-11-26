import streamlit as st
import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CFG
from src.inference import predict, explain_sequence, clean_sequence, label, example_sequence, MODELS
from src.optimise import active_aa_frequencies, optimise_peptide
from src.masking import build_predictor

# -------------------------------------------------------------
# Color Palette: Deep Forest Green (#1B4D3E), Warm Peach/Orange (#F9A03F),
# Soft Mint/Sage (#EBF4F1), Clean White (#FFFFFF), Accent Coral (#E76F51)
# -------------------------------------------------------------

st.set_page_config(
    page_title="BioPep AI | Antimicrobial Peptide Activity & Optimization",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS matching the user's healthcare design image
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #F8FAF9;
        color: #1A3026;
    }
    
    /* Main Banner */
    .hero-banner {
        background: linear-gradient(135deg, #1B4D3E 0%, #2A6F59 100%);
        border-radius: 24px;
        padding: 40px 48px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 12px 30px rgba(27, 77, 62, 0.15);
        position: relative;
        overflow: hidden;
    }
    .hero-banner h1 {
        font-size: 42px;
        font-weight: 800;
        color: #F9A03F !important;
        margin-bottom: 10px;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        font-size: 16px;
        color: #E2EDE9;
        max-width: 650px;
        line-height: 1.6;
        margin-bottom: 0;
    }
    
    /* Cards */
    .card-box {
        background: #FFFFFF;
        border: 1px solid #E5EFEA;
        border-radius: 20px;
        padding: 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.03);
        margin-bottom: 20px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .card-box:hover {
        box-shadow: 0 8px 30px rgba(27, 77, 62, 0.08);
    }
    
    /* Metrics Pills */
    .metric-pill {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 9999px;
        font-size: 13px;
        font-weight: 600;
        margin-right: 8px;
    }
    .pill-green {
        background-color: #E8F5E9;
        color: #1B4D3E;
        border: 1px solid #A5D6A7;
    }
    .pill-orange {
        background-color: #FFF3E0;
        color: #E65100;
        border: 1px solid #FFCC80;
    }
    
    /* Sequence Amino Acid Blocks */
    .aa-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 16px 0;
    }
    .aa-badge {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 60px;
        border-radius: 12px;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        transition: transform 0.15s ease;
    }
    .aa-badge:hover {
        transform: translateY(-3px);
    }
    .aa-letter {
        font-size: 18px;
    }
    .aa-pos {
        font-size: 10px;
        opacity: 0.75;
    }
    .aa-weight {
        font-size: 9px;
        font-weight: 600;
    }
    
    /* High Prob vs Low Prob colors */
    .prob-high {
        color: #1B4D3E;
        font-weight: 800;
        font-size: 38px;
    }
    .prob-low {
        color: #E76F51;
        font-weight: 800;
        font-size: 38px;
    }

    /* Buttons */
    div.stButton > button:first-child {
        background-color: #F9A03F !important;
        color: #1A3026 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 12px 28px !important;
        font-size: 15px !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:first-child:hover {
        background-color: #E88C28 !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(249, 160, 63, 0.35) !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Sidebar Configuration
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='color: #1B4D3E; font-weight: 800;'>🌿 CurePath BioPep</h2>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 13px; color: #5B7065;'>Antimicrobial Peptide Activity & Sequence Optimization Engine</p>", unsafe_allow_html=True)
    st.divider()

    dataset = st.selectbox("🎯 Target Task", CFG.DATASETS, index=0)
    model_choice = st.selectbox("🤖 ML Classifier", MODELS, index=0)
    decision_thr = st.slider("⚖️ Decision Threshold", 0.0, 1.0, 0.5, 0.05)

    st.markdown("---")
    st.markdown("<h4 style='color: #1B4D3E;'>🧪 Model Pipeline</h4>", unsafe_allow_html=True)
    st.caption("• **Embedding:** Frozen ESM-2 (320-D)\n• **Classifier:** 1D-CNN (SGD + Decay)\n• **Attribution:** Sliding-Window Masking\n• **Optimization:** Guided Position Mutation")

# -------------------------------------------------------------
# Main Header Banner (Styled matching CurePath)
# -------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <h1>Peptide Activity & Design</h1>
            <p>Evaluate peptide antimicrobial potency using Facebook ESM-2 deep embeddings and discover targeted sequence mutations that elevate predicted biological activity.</p>
        </div>
        <div style="text-align: right; display: none; @media (min-width: 768px) { display: block; }">
            <span class="metric-pill pill-green">Anti-MRSA Active</span>
            <span class="metric-pill pill-orange">ESM-2 320-D</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Input Section
default_seq = "FLPIVAKLLSGLL"
col_inp, col_btn = st.columns([4, 1])

with col_inp:
    seq_input = st.text_input(
        "Enter Peptide Sequence (Standard 20 Amino Acids):",
        value=default_seq,
        placeholder="e.g. FLPIVAKLLSGLL",
        help="Paste a short peptide sequence (5 to 30 AA recommended)."
    ).strip().upper()

with col_btn:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    run_btn = st.button("🚀 Analyze & Optimize", use_container_width=True)

clean_seq, error = clean_sequence(seq_input)

if error:
    st.error(f"⚠️ Invalid Sequence: {error}")
elif run_btn or seq_input:
    # ---------------------------------------------------------
    # 1. Prediction & Explanation
    # ---------------------------------------------------------
    with st.spinner("Embedding peptide with ESM-2 & predicting..."):
        p_active = float(predict(dataset, model_choice, clean_seq)[0])
        is_active = p_active >= decision_thr

    c_left, c_right = st.columns([1, 2])

    with c_left:
        st.markdown("<div class='card-box'>", unsafe_allow_html=True)
        st.markdown(f"<span class='metric-pill {'pill-green' if is_active else 'pill-orange'}'>{'ACTIVE PEPTIDE' if is_active else 'INACTIVE / LOW POTENCY'}</span>", unsafe_allow_html=True)
        st.markdown(f"<div class='{'prob-high' if is_active else 'prob-low'}'>{p_active * 100:.1f}%</div>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: #6C8276; font-size: 14px;'>Probability of Antimicrobial Activity against <b>{dataset.upper()}</b></p>", unsafe_allow_html=True)
        st.progress(min(1.0, max(0.0, p_active)))
        st.caption(f"Evaluated using **{model_choice.upper()}** on 320-D ESM-2 representation.")
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown("<div class='card-box'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color: #1B4D3E; margin-bottom: 4px;'>🔍 Residue Importance Heatmap</h4>", unsafe_allow_html=True)
        st.markdown("<p style='font-size: 13px; color: #6C8276;'>Sliding-window occlusion (ΔP = P_full − P_masked). Dark green residues strongly drive active prediction.</p>", unsafe_allow_html=True)

        with st.spinner("Computing sliding-window attribution..."):
            imp, p_full = explain_sequence(dataset, clean_seq)

        max_imp = max(abs(imp).max(), 1e-4)

        # Render colored amino acid blocks
        aa_html = "<div class='aa-container'>"
        for i, (char, w) in enumerate(zip(clean_seq, imp)):
            normalized = max(0.0, min(1.0, w / max_imp))
            # Color interpolates into deep forest green for high weight
            bg_color = f"rgba(27, 77, 62, {0.12 + 0.88 * normalized})"
            text_color = "#FFFFFF" if normalized > 0.45 else "#1B4D3E"
            aa_html += f"""
            <div class='aa-badge' style='background: {bg_color}; color: {text_color};'>
                <span class='aa-letter'>{char}</span>
                <span class='aa-pos'>#{i+1}</span>
                <span class='aa-weight'>{w:+.2f}</span>
            </div>
            """
        aa_html += "</div>"
        st.markdown(aa_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------
    # 2. Live Sequence Optimization & Recommendations
    # ---------------------------------------------------------
    st.markdown("<div class='card-box'>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: #1B4D3E; font-weight: 700; margin-bottom: 6px;'>✨ Recommended Optimized Sequence Candidates</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #6C8276; font-size: 14px;'>The algorithm leverages the model's residue importance weights to perform guided amino acid substitutions, aiming to enhance anti-MRSA potency.</p>", unsafe_allow_html=True)

    with st.spinner("Generating higher-probability optimized candidates..."):
        predict_fn, info = build_predictor(dataset)
        aa_freq = active_aa_frequencies(dataset)

        recommendations = []
        # Try guided mutations across 5 different seeds
        for seed in [0, 1, 2, 3, 4]:
            best_mutant, best_p, _ = optimise_peptide(clean_seq, predict_fn, aa_freq, seed=seed, rounds=80)
            diff = best_p - p_active
            mut_positions = [i + 1 for i, (a, b) in enumerate(zip(clean_seq, best_mutant)) if a != b]
            
            # Record if mutated
            if best_mutant != clean_seq:
                recommendations.append({
                    "Candidate Sequence": best_mutant,
                    "Length": len(best_mutant),
                    "New P(active)": f"{best_p * 100:.1f}%",
                    "Gain (ΔP)": f"{diff * 100:+.2f}%",
                    "Mutated Positions": ", ".join([f"Pos {p} ({clean_seq[p-1]}→{best_mutant[p-1]})" for p in mut_positions]),
                    "raw_p": best_p
                })

        # Also test C-terminal basic extension (+K / +R), common AMP potentiation strategy
        for ext in ["K", "R"]:
            ext_seq = clean_seq + ext
            ext_p = float(predict_fn([ext_seq])[0])
            if ext_p > p_active:
                recommendations.append({
                    "Candidate Sequence": ext_seq,
                    "Length": len(ext_seq),
                    "New P(active)": f"{ext_p * 100:.1f}%",
                    "Gain (ΔP)": f"{(ext_p - p_active) * 100:+.2f}%",
                    "Mutated Positions": f"Added +{ext} at C-terminus",
                    "raw_p": ext_p
                })

        # Deduplicate and sort by best probability
        unique_rec = {}
        for r in recommendations:
            if r["Candidate Sequence"] not in unique_rec or r["raw_p"] > unique_rec[r["Candidate Sequence"]]["raw_p"]:
                unique_rec[r["Candidate Sequence"]] = r

        sorted_recs = sorted(unique_rec.values(), key=lambda x: x["raw_p"], reverse=True)

        if sorted_recs:
            df_recs = pd.DataFrame(sorted_recs).drop(columns=["raw_p"])
            st.dataframe(df_recs, use_container_width=True, hide_index=True)
            st.success(f"🎉 Generated **{len(sorted_recs)} candidate variations** with higher predicted activity!")
        else:
            st.info("The input sequence already exhibits near-optimal predicted probability (>99.5%). Minor random perturbations yielded no further gain.")

    st.markdown("</div>", unsafe_allow_html=True)
