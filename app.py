import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ============================================
# PAGE CONFIG + GLOBAL STYLE
# ============================================
st.set_page_config(
    page_title="Relationship Predictor 💙",
    page_icon="💙",
    layout="wide"
)

# Custom CSS for beautiful UI
st.markdown("""
<style>

    /* ------------------------ GLOBAL SETTINGS ------------------------ */

    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;900&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Poppins', sans-serif !important;
        color: #0d47a1 !important;
        scroll-behavior: smooth !important;
    }

    /* Smooth fade-in animation for all components */
    .stApp {
        animation: fadeIn 0.9s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Background soft gradient */
    .stApp {
        background: linear-gradient(135deg, #dbeafe 0%, #ffffff 40%, #e8f0fe 100%) !important;
        background-attachment: fixed;
    }

    /* ------------------------ MODERN NAVBAR ------------------------ */

    .stTabs {
        background: rgba(255,255,255,0.45) !important;
        backdrop-filter: blur(14px);
        padding: 15px 20px;
        border-radius: 22px;
        margin-bottom: 25px;
        box-shadow: 0px 10px 28px rgba(0,0,0,0.18);
        animation: fadeIn 1s ease;
    }

    .stTabs [role="tab"] {
        background: rgba(187, 222, 251, 0.8) !important;
        padding: 12px 26px !important;
        margin-right: 12px !important;
        border-radius: 30px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        color: #0d47a1 !important;
        transition: all 0.25s ease-in-out !important;
        border: none !important;
    }

    .stTabs [role="tab"]:hover {
        background: rgba(144, 202, 249, 0.9) !important;
        transform: translateY(-2px);
        box-shadow: 0px 4px 12px rgba(0,0,0,0.25);
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0d47a1, #1565c0) !important;
        color: white !important;
        font-weight: 700 !important;
        transform: translateY(-2px);
        box-shadow: 0px 5px 15px rgba(0,0,0,0.3);
    }

    .stTabs [aria-selected="true"]::after {
        content: "";
        display: block;
        margin: 6px auto 0 auto;
        width: 45%;
        height: 3px;
        background: white;
        border-radius: 10px;
        animation: underlineGrow 0.3s ease-out forwards;
    }

    @keyframes underlineGrow {
        from { width: 0; opacity: 0; }
        to { width: 45%; opacity: 1; }
    }

    /* ------------------------ CARDS ------------------------ */
    .card {
        background: rgba(255,255,255,0.7);
        backdrop-filter: blur(18px);
        padding: 30px;
        border-radius: 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.18);
        transition: all 0.25s ease;
        animation: fadeIn 1s ease;
    }

    .card:hover {
        transform: translateY(-6px);
        box-shadow: 0 15px 40px rgba(0,0,0,0.25);
    }

    /* ------------------------ INPUTS ------------------------ */

    .stTextInput>div>div>input,
    .stNumberInput>div>div>input {
        background: rgba(255,255,255,0.85) !important;
        border: 2px solid #90caf9 !important;
        border-radius: 14px !important;
        padding: 12px 15px !important;
        font-size: 16px !important;
        font-weight: 500;
        color: #0d47a1 !important;
        box-shadow: inset 0 1px 4px rgba(0,0,0,0.12) !important;
        transition: 0.2s ease;
    }

    .stTextInput>div>div>input::placeholder,
    .stNumberInput>div>div>input::placeholder {
        color: #5c7fa8 !important;
        opacity: 1 !important;
    }

    .stTextInput>div>div>input:focus,
    .stNumberInput>div>div>input:focus {
        border-color: #1565c0 !important;
        box-shadow: 0 0 12px rgba(21,101,192,0.35) !important;
        background: rgba(255,255,255,0.95) !important;
    }

    /* +/- button */
    .stNumberInput button {
        background: #e3f2fd !important;
        border-radius: 10px !important;
        color: #0d47a1 !important;
    }

    /* ------------------------ BUTTONS ------------------------ */

    .stButton>button {
        background: linear-gradient(90deg, #0d47a1, #1976d2);
        color: white !important;
        padding: 13px 26px;
        border-radius: 14px;
        border: none;
        font-weight: 600 !important;
        font-size: 16px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.25);
        transition: all 0.3s ease;
        animation: fadeIn 0.8s ease;
    }

    .stButton>button:hover {
        background: linear-gradient(90deg, #1976d2, #0d47a1);
        transform: translateY(-3px);
        box-shadow: 0px 8px 20px rgba(0,0,0,0.35);
    }

    /* ------------------------ PREDICTION BOX ------------------------ */
    .prediction-box {
        padding: 20px;
        background: linear-gradient(90deg, #0d47a1, #1976d2);
        color: white !important;
        font-size: 30px;
        font-weight: 700;
        text-align: center;
        border-radius: 18px;
        box-shadow: 0 12px 28px rgba(0,0,0,0.35);
        animation: fadeIn 1s ease;
    }

    /* ------------------------ FILE UPLOAD ------------------------ */

    .stFileUploader>div>div {
        background: rgba(255,255,255,0.7) !important;
        border-radius: 15px !important;
        border: 2px dashed #64b5f6 !important;
        padding: 20px !important;
        transition: 0.3s ease;
    }
    .stFileUploader>div>div:hover {
        border-color: #1976d2 !important;
        background: rgba(255,255,255,0.9) !important;
    }

</style>

""", unsafe_allow_html=True)




# ============================================
# LOAD MODELS + PREPROCESSOR + LOOKUP
# ============================================
preprocessor = joblib.load("preprocessor.pkl")
poly = joblib.load("poly_transformer.pkl")
models = joblib.load("elasticnet_models.pkl")
lookup = pd.read_csv("feature_lookup.csv")

feat_map = dict(zip(lookup["feature_code"], lookup["relevance"]))
cat_feats = lookup[lookup["type"] == "categorical"]["feature_code"].tolist()
num_feats = lookup[lookup["type"] == "numeric"]["feature_code"].tolist()
original_features = cat_feats + num_feats


# ============================================
# PIPELINE PREDICTION FUNCTION
# ============================================
def pipeline_predict(df_original):
    top_feats = poly.feature_names_in_
    poly_input_df = df_original[top_feats]

    poly_features = poly.transform(poly_input_df)
    poly_df = pd.DataFrame(poly_features, columns=poly.get_feature_names_out(top_feats))

    poly_new = [c for c in poly_df.columns if c not in top_feats]
    df_full = pd.concat([df_original, poly_df[poly_new]], axis=1)

    X = preprocessor.transform(df_full)
    preds = np.mean([m.predict(X) for m in models], axis=0)

    return preds


# ============================================
# TABS UI
# ============================================
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "📝 Manual Prediction", "📂 CSV Upload", "📘 Model Info"])

# ============================================
# HOME TAB
# ============================================
with tab1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.title("💙 Relationship Probability Prediction App")
    st.write("""
This application uses a **Machine Learning model** to predict  
the likelihood (0–100%) of a student being in a relationship  
based on **33 anonymized features**.

✨ **Features of this app**  
- Beautiful and user-friendly UI  
- Manual input prediction  
- CSV bulk prediction  
- Polynomial interactions + ElasticNet model  
- 5-Fold Ensemble for stability  
    """)
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================
# MANUAL PREDICTION TAB
# ============================================
with tab2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("📝 Manual Prediction")

    cols = st.columns(3)
    input_dict = {}

    for idx, f in enumerate(original_features):
        label = feat_map.get(f, f)
        col = cols[idx % 3]

        if f in cat_feats:
            val = col.text_input(f"{label} ({f})")
        else:
            val = col.number_input(f"{label} ({f})", value=0.0)

        input_dict[f] = val

    if st.button("🔮 Predict"):
        df_input = pd.DataFrame([input_dict])
        pred = pipeline_predict(df_input)[0]

        st.markdown(f"<div class='prediction-box'>Predicted Probability: <b>{pred:.2f} / 100</b></div>",
                    unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================
# CSV UPLOAD TAB
# ============================================
with tab3:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("📂 Upload CSV for Bulk Prediction")
    st.write("Upload a CSV containing the original 33 features (F1–F33).")

    file = st.file_uploader("Choose CSV File", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.write("### Preview:", df.head())

        preds = pipeline_predict(df)
        df["relationship_probability"] = preds

        st.write("### Predictions:", df.head())

        st.download_button(
            "⬇ Download Predictions",
            df.to_csv(index=False),
            "predictions.csv",
            "text/csv"
        )

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================
# MODEL INFO TAB
# ============================================
with tab4:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.header("📘 Model Information")

    st.write("""
### 📌 Model Summary  
- **ElasticNet Regression**  
- **Degree-2 Polynomial Interactions**  
- **5-Fold Ensemble**  
- **StandardScaling + OneHotEncoding**  
""")

    st.write("### 📑 Feature Information")
    st.dataframe(lookup, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)
