# ============================================================
# STEP 3: STREAMLIT PREDICTION APP
# Drug Toxicity Prediction - CodeCure Biohackathon Track A
# Run with: streamlit run 3_app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, AllChem
import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------
st.set_page_config(
    page_title="Drug Toxicity Predictor",
    page_icon="💊",
    layout="wide"
)

# -------------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------------
st.markdown("""
<style>
    .stApp, [data-testid="stAppViewContainer"] {
        color: var(--text-color);
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #0d47a1 0%, #1565c0 50%, #1e88e5 100%);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; color: white !important; }
    .hero p { margin: 0.5rem 0 0 0; opacity: 0.92; font-size: 1rem; color: white !important; }
    .panel {
        border: 1px solid rgba(128, 128, 128, 0.35);
        border-radius: 12px;
        padding: 1rem;
        background: var(--secondary-background-color);
        color: var(--text-color);
    }
    .mini-card {
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.35);
        padding: 0.75rem 0.9rem;
        background: var(--secondary-background-color);
        color: var(--text-color);
        margin-bottom: 0.6rem;
    }
    .mini-card b { font-size: 0.9rem; color: var(--text-color); }
    .result-toxic {
        background: #ffebee;
        border: 1px solid #ffcdd2;
        border-left: 5px solid #e53935;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
        color: #1f2937;
    }
    .result-safe {
        background: #e8f5e9;
        border: 1px solid #c8e6c9;
        border-left: 5px solid #43a047;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
        color: #1f2937;
    }
    .result-toxic h3, .result-toxic p,
    .result-safe h3, .result-safe p {
        color: inherit;
    }

    @media (prefers-color-scheme: dark) {
        .result-toxic {
            background: #3a1f24;
            border: 1px solid #6f2f3a;
            border-left: 5px solid #ef5350;
            color: #f3f4f6;
        }
        .result-safe {
            background: #1f3326;
            border: 1px solid #2f6f48;
            border-left: 5px solid #66bb6a;
            color: #f3f4f6;
        }
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------
@st.cache_resource
def load_model():
    try:
        model = joblib.load('best_model.pkl')
        return model
    except FileNotFoundError:
        return None


# -------------------------------------------------------
# FEATURE EXTRACTION (must match preprocessing)
# -------------------------------------------------------

def smiles_to_features(smiles, n_bits=2048):
    """Generate Morgan fingerprint + descriptors from SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    # Morgan fingerprint
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    fp_arr = np.array(list(fp))

    # Molecular descriptors
    desc = {}
    for name, func in Descriptors.descList:
        try:
            desc[name] = func(mol)
        except:
            desc[name] = 0.0

    desc_arr = np.array(list(desc.values()))
    desc_arr = np.nan_to_num(desc_arr, nan=0.0, posinf=0.0, neginf=0.0)

    features = np.concatenate([fp_arr, desc_arr]).reshape(1, -1)
    return features, mol


# -------------------------------------------------------
# KNOWN EXAMPLE SMILES
# -------------------------------------------------------
EXAMPLES = {
    "Aspirin (Safe)":        "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine (Safe)":       "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
    "Paracetamol (Safe)":    "CC(=O)Nc1ccc(O)cc1",
    "Ibuprofen (Safe)":      "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "Naproxen (Safe)":       "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1",
    "Metformin (Safe)":      "N=C(N)NC(=N)N",
    "Ethanol (Safe)":        "CCO",
    "Glucose (Safe)":        "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O",
    "Urea (Safe)":           "NC(=O)N",
    "Lactic Acid (Safe)":    "CC(O)C(=O)O",
    "Benzene (Toxic)":       "c1ccccc1",
    "Toluene (Toxic)":       "Cc1ccccc1",
    "Phenol (Toxic)":        "Oc1ccccc1",
    "Aflatoxin B1 (Toxic)":  "O=C1Oc2cccc3c2[C@@H]1CC(=O)c1c3oc2c(OC)cccc12",
    "Nitrobenzene (Toxic)":  "O=[N+]([O-])c1ccccc1",
    "Aniline (Toxic)":       "Nc1ccccc1",
    "Formaldehyde (Toxic)":  "C=O",
    "Acetaldehyde (Toxic)":  "CC=O",
    "Chloroform (Toxic)":    "ClC(Cl)Cl",
    "Carbon Tetrachloride (Toxic)": "ClC(Cl)(Cl)Cl",
    "Vinyl Chloride (Toxic)": "C=CCl",
}


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <h1>💊 Drug Toxicity Predictor</h1>
            <p>Modern AI screening interface for rapid toxicity risk assessment from SMILES input.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_sidebar(model):
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["Predict", "About"], index=0)
    st.sidebar.markdown("---")

    st.sidebar.header("Example Molecules")
    selected_example = st.sidebar.selectbox("Load example:", ["-- Select --"] + list(EXAMPLES.keys()))
    return page, selected_example


def render_about_page(model):
    st.markdown("### About This Model")
    model_state = "trained model loaded" if model is not None else "demo mode (model file not loaded)"
    st.markdown(
        f"""
        This app predicts potential drug toxicity from a SMILES string using machine learning.
        It combines Morgan fingerprints and RDKit molecular descriptors, then applies a trained classifier
        to estimate toxicity risk with a confidence score. Current status: **{model_state}**.
        """
    )

    st.markdown("### What It Does")
    st.markdown("- Processes chemical structure from SMILES input")
    st.markdown("- Predicts Toxic vs Non-Toxic")
    st.markdown("- Shows risk score and molecular properties")
    st.markdown("- Supports quick screening of new compounds")


def render_summary_cards():
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    with summary_col1:
        st.markdown('<div class="mini-card"><b>Coverage</b><br>Tox21 multi-endpoint benchmark</div>', unsafe_allow_html=True)
    with summary_col2:
        st.markdown('<div class="mini-card"><b>Modeling</b><br>Ensemble + linear baseline</div>', unsafe_allow_html=True)
    with summary_col3:
        st.markdown('<div class="mini-card"><b>Explainability</b><br>SHAP descriptor attribution</div>', unsafe_allow_html=True)


def get_default_smiles(selected_example):
    if selected_example != "-- Select --":
        return EXAMPLES[selected_example]
    return ""


def align_features_to_model(features, model):
    expected = model.n_features_in_
    actual = features.shape[1]
    if actual > expected:
        return features[:, :expected]
    if actual < expected:
        pad = np.zeros((1, expected - actual))
        return np.concatenate([features, pad], axis=1)
    return features


def run_prediction(model, features):
    if model is None:
        st.warning("⚠️ Model not loaded — showing demo predictions.")
        toxic_prob = np.random.uniform(0.2, 0.9)
        pred = 1 if toxic_prob > 0.5 else 0
        return pred, toxic_prob

    aligned_features = align_features_to_model(features, model)
    proba = model.predict_proba(aligned_features)[0]
    pred = model.predict(aligned_features)[0]
    return pred, proba[1]


def render_result_card(pred, toxic_prob):
    if pred == 1:
        st.markdown(f"""
        <div class="result-toxic">
            <h3>⚠️ TOXIC</h3>
            <p>This compound is predicted to be <b>TOXIC</b> with {toxic_prob*100:.1f}% confidence.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-safe">
            <h3>✅ NON-TOXIC</h3>
            <p>This compound is predicted to be <b>NON-TOXIC</b> with {(1-toxic_prob)*100:.1f}% confidence.</p>
        </div>
        """, unsafe_allow_html=True)


def render_probability_plot(toxic_prob):
    fig, ax = plt.subplots(figsize=(6, 1.5))
    ax.barh(['Toxicity Risk'], [toxic_prob], color='#f44336' if toxic_prob > 0.5 else '#4caf50', height=0.5)
    ax.barh(['Toxicity Risk'], [1 - toxic_prob], left=[toxic_prob], color='#e0e0e0', height=0.5)
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color='black', linestyle='--', lw=1, label='Threshold')
    ax.set_xlabel('Probability')
    ax.set_title(f'Toxic Probability: {toxic_prob:.3f}')
    ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)


def build_property_table(mol):
    return pd.DataFrame({
        'Property': ['Molecular Weight', 'LogP', 'H-Bond Donors', 'H-Bond Acceptors', 'TPSA', 'Rotatable Bonds'],
        'Value': [
            f'{Descriptors.MolWt(mol):.2f} g/mol',
            f'{Descriptors.MolLogP(mol):.2f}',
            str(Descriptors.NumHDonors(mol)),
            str(Descriptors.NumHAcceptors(mol)),
            f'{Descriptors.TPSA(mol):.2f} Å²',
            str(Descriptors.NumRotatableBonds(mol))
        ],
        'Lipinski Rule': ['≤ 500', '≤ 5', '≤ 5', '≤ 10', '≤ 140', '≤ 10']
    })


# -------------------------------------------------------
# MAIN APP
# -------------------------------------------------------

def main():
    render_hero()

    model = load_model()

    page, selected_example = render_sidebar(model)

    if page == "About":
        render_about_page(model)
        st.markdown("---")
        st.markdown("""
        <div style='text-align:center; color:var(--text-color); opacity:0.75; font-size:0.9rem'>
            Built by <b>Pratibha Kumari</b> | Drug Toxicity Prediction AI<br>
            Powered by RDKit, XGBoost, SHAP, and Streamlit
        </div>
        """, unsafe_allow_html=True)
        return

    render_summary_cards()

    # Main input area
    st.markdown("### Input Molecule")
    col1, col2 = st.columns([2, 1])

    with col1:
        default_smiles = get_default_smiles(selected_example)

        smiles_input = st.text_input(
            "Enter SMILES string:",
            value=default_smiles,
            placeholder="Select an example from sidebar to avoid typing errors"
        )

        predict_btn = st.button("🔍 Predict Toxicity", type="primary", width='stretch')

    with col2:
        st.markdown("### Quick Specs")
        st.markdown('<div class="panel"><b>Inference:</b> Binary toxicity risk<br><b>Input:</b> SMILES<br><b>Pipeline:</b> Fingerprint + Descriptor fusion</div>', unsafe_allow_html=True)

    # Prediction
    if predict_btn and smiles_input:
        st.markdown("---")
        features, mol = smiles_to_features(smiles_input)

        if mol is None:
            st.error("❌ Invalid SMILES string. Please check your input.")
            return

        col_a, col_b = st.columns([1, 2])

        with col_a:
            st.subheader("Molecule Structure")
            img = Draw.MolToImage(mol, size=(350, 280))
            st.image(img, width='stretch')

        with col_b:
            st.subheader("Prediction Results")

            pred, toxic_prob = run_prediction(model, features)
            render_result_card(pred, toxic_prob)

            metric1, metric2, metric3 = st.columns(3)
            with metric1:
                st.metric("Toxic Risk", f"{toxic_prob*100:.1f}%")
            with metric2:
                st.metric("Non-Toxic Confidence", f"{(1-toxic_prob)*100:.1f}%")
            with metric3:
                st.metric("Decision Threshold", "50%")

            st.progress(float(toxic_prob), text=f"Toxicity score: {toxic_prob:.3f}")

            # Probability gauge
            st.subheader("Toxicity Probability")
            render_probability_plot(toxic_prob)

            # Molecular properties
            st.subheader("🔢 Key Molecular Properties")
            props = build_property_table(mol)
            st.dataframe(props, width='stretch', hide_index=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:var(--text-color); opacity:0.75; font-size:0.9rem'>
        Built by <b>Pratibha Kumari</b> | Drug Toxicity Prediction AI<br>
        Powered by RDKit, XGBoost, SHAP, and Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
