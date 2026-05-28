import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import shap
import warnings
import pickle
import os

warnings.filterwarnings("ignore")

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Risk Predictor",
    page_icon="🏥",
    layout="wide",
)

# ─── Load or train model ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """
    Load pre-trained model + explainer from disk if they exist,
    otherwise train fresh from the dataset.
    Cached so it only runs once per session.
    """
    MODEL_PATH    = "model.pkl"
    EXPLAINER_PATH = "explainer.pkl"

    if os.path.exists(MODEL_PATH) and os.path.exists(EXPLAINER_PATH):
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        with open(EXPLAINER_PATH, "rb") as f:
            explainer = pickle.load(f)
        return bundle["model"], bundle["rf_model"], bundle["feature_names"], explainer

    # ── Train from scratch ──
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    df = pd.read_csv("disease_prediction.csv")
    X  = df.drop(columns=["disease", "patient_id"])
    y  = df["disease"].map({"No": 0, "Yes": 1})

    numeric_features     = ["age","glucose_mg_dl","cholesterol_mg_dl",
                             "systolic_bp","diastolic_bp","bmi","heart_rate"]
    categorical_features = ["gender","smoking","alcohol_consumption",
                             "physical_activity","family_history"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(),              numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    rf_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    rf_model.fit(X_train, y_train)

    feature_names = preprocessor.get_feature_names_out()

    # Build SHAP explainer on a background sample for speed
    X_train_tf  = preprocessor.transform(X_train)
    background  = shap.sample(pd.DataFrame(X_train_tf, columns=feature_names), 100)
    explainer   = shap.TreeExplainer(rf_model.named_steps["classifier"],
                                      data=background)

    bundle = {"model": model, "rf_model": rf_model, "feature_names": feature_names}
    with open(MODEL_PATH,    "wb") as f: pickle.dump(bundle,    f)
    with open(EXPLAINER_PATH,"wb") as f: pickle.dump(explainer, f)

    return model, rf_model, feature_names, explainer


model, rf_model, feature_names, explainer = load_model()


# ─── Helper: synced slider and number input ──────────────────────────────────
def synced_slider_number(label, min_val, max_val, default_val, step=1, key_prefix=""):
    slider_key = f"{key_prefix}_slider"
    input_key = f"{key_prefix}_input"

    # Ensure value type consistency (float vs int)
    if isinstance(default_val, float):
        min_val = float(min_val)
        max_val = float(max_val)
        step = float(step)
    else:
        min_val = int(min_val)
        max_val = int(max_val)
        step = int(step)

    # Initialize session state values if they don't exist
    if slider_key not in st.session_state:
        st.session_state[slider_key] = default_val
    if input_key not in st.session_state:
        st.session_state[input_key] = default_val

    # Callback functions to keep them in sync
    def on_slider_change():
        st.session_state[input_key] = st.session_state[slider_key]

    def on_input_change():
        st.session_state[slider_key] = st.session_state[input_key]

    st.markdown(f"<span style='font-size: 14px; font-weight: 500;'>{label}</span>", unsafe_allow_html=True)
    col1, col2 = st.columns([3, 2])
    with col1:
        st.slider(
            label,
            min_value=min_val,
            max_value=max_val,
            step=step,
            key=slider_key,
            on_change=on_slider_change,
            label_visibility="collapsed"
        )
    with col2:
        st.number_input(
            label,
            min_value=min_val,
            max_value=max_val,
            step=step,
            key=input_key,
            on_change=on_input_change,
            label_visibility="collapsed"
        )
    return st.session_state[slider_key]


# ─── Helper: build patient DataFrame ─────────────────────────────────────────
def make_patient_df(age, gender, glucose, cholesterol, sys_bp, dia_bp,
                    bmi, heart_rate, smoking, alcohol, activity, family):
    return pd.DataFrame({
        "age":               [age],
        "gender":            [gender],
        "glucose_mg_dl":     [glucose],
        "cholesterol_mg_dl": [cholesterol],
        "systolic_bp":       [sys_bp],
        "diastolic_bp":      [dia_bp],
        "bmi":               [bmi],
        "heart_rate":        [heart_rate],
        "smoking":           [smoking],
        "alcohol_consumption": [alcohol],
        "physical_activity": [activity],
        "family_history":    [family],
    })


# ─── Helper: SHAP waterfall figure ───────────────────────────────────────────
def shap_waterfall_fig(patient_df, title):
    preprocessor_step   = rf_model.named_steps["preprocessor"]
    patient_transformed = preprocessor_step.transform(patient_df)
    patient_shap_df     = pd.DataFrame(patient_transformed, columns=feature_names)
    sv                  = explainer(patient_shap_df)

    fig, ax = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(sv[0, :, 1], max_display=12, show=False)
    plt.title(title, fontsize=11, fontweight="bold", pad=12)
    plt.tight_layout()
    return fig, sv


# ─── UI ───────────────────────────────────────────────────────────────────────
st.title("🏥 Disease Risk Predictor")
st.markdown(
    "Enter a patient's clinical measurements and lifestyle details below. "
    "The model will estimate their disease probability and explain **why** "
    "using SHAP — showing exactly which factors drove the prediction."
)
st.divider()

# ── Sidebar: patient inputs ───────────────────────────────────────────────────
with st.sidebar:
    st.header("🧑‍⚕️ Patient Details")
    st.subheader("Demographics")
    age    = synced_slider_number("Age", 10, 100, 45, key_prefix="age")
    gender = st.selectbox("Gender", ["Male", "Female"])

    st.subheader("Clinical Measurements")
    glucose      = synced_slider_number("Glucose (mg/dL)", 50, 300, 100, key_prefix="glucose")
    cholesterol  = synced_slider_number("Cholesterol (mg/dL)", 100, 400, 200, key_prefix="cholesterol")
    sys_bp       = synced_slider_number("Systolic BP (mmHg)", 80, 200, 120, key_prefix="sys_bp")
    dia_bp       = synced_slider_number("Diastolic BP (mmHg)", 50, 130, 80, key_prefix="dia_bp")
    bmi          = synced_slider_number("BMI", 10.0, 50.0, 24.0, step=0.1, key_prefix="bmi")
    heart_rate   = synced_slider_number("Heart Rate (bpm)", 40, 150, 72, key_prefix="heart_rate")

    st.subheader("Lifestyle Factors")
    smoking  = st.selectbox("Smoking",              ["No", "Yes"])
    alcohol  = st.selectbox("Alcohol Consumption",  ["No", "Yes"])
    activity = st.selectbox("Physical Activity",    ["Low", "Medium", "High"])
    family   = st.selectbox("Family History of Disease", ["No", "Yes"])

    predict_btn = st.button("🔍 Predict & Explain", type="primary", use_container_width=True)

# ── Main panel ────────────────────────────────────────────────────────────────
if predict_btn:
    patient_df = make_patient_df(age, gender, glucose, cholesterol,
                                 sys_bp, dia_bp, bmi, heart_rate,
                                 smoking, alcohol, activity, family)

    # ── Predictions from both models ──
    prob_lr = model.predict_proba(patient_df)[0][1]
    prob_rf = rf_model.predict_proba(patient_df)[0][1]
    pred_rf = rf_model.predict(patient_df)[0]

    risk_level = ("🔴 HIGH"   if prob_rf >= 0.70 else
                  "🟡 MEDIUM" if prob_rf >= 0.40 else
                  "🟢 LOW")

    # ── Result cards ──
    st.subheader("📊 Prediction Results")
    col1, col2, col3 = st.columns(3)

    with col1:
        verdict = "⚠️ Diseased" if pred_rf == 1 else "✅ Not Diseased"
        st.metric("Prediction (Random Forest)", verdict)

    with col2:
        st.metric("Disease Probability (RF)", f"{prob_rf*100:.1f}%")

    with col3:
        st.metric("Risk Level", risk_level)

    st.progress(float(prob_rf), text=f"Disease Risk: {prob_rf*100:.1f}%")

    # ── Model agreement ──
    with st.expander("📈 Model Comparison (Logistic Regression vs Random Forest)"):
        comp_df = pd.DataFrame({
            "Model":       ["Logistic Regression", "Random Forest"],
            "Probability": [f"{prob_lr*100:.1f}%",  f"{prob_rf*100:.1f}%"],
            "Prediction":  [
                "Diseased" if prob_lr >= 0.5 else "Not Diseased",
                "Diseased" if prob_rf >= 0.5 else "Not Diseased",
            ]
        })
        st.table(comp_df)
        agree = (prob_lr >= 0.5) == (prob_rf >= 0.5)
        if agree:
            st.success("✅ Both models agree on the prediction.")
        else:
            st.warning("⚠️ Models disagree — this is a borderline case. "
                       "Clinical judgement is especially important here.")

    st.divider()

    # ── SHAP Explanation ──
    st.subheader("🔍 Why did the model make this prediction?")
    st.markdown(
        "The chart below uses **SHAP values** to explain the prediction feature by feature. "
        "Each bar shows one input's contribution:\n\n"
        "- 🔴 **Red bars (pointing right)** → pushed the prediction **toward Diseased**\n"
        "- 🔵 **Blue bars (pointing left)** → pushed the prediction **toward Not Diseased**\n"
        "- The length of each bar = how strongly that feature influenced the result\n"
        "- **E[f(x)]** = what the model predicts for an *average* patient (the baseline)\n"
        "- **f(x)** = this patient's final predicted probability"
    )

    with st.spinner("Computing SHAP values…"):
        title = (f"{'⚠️ Diseased' if pred_rf==1 else '✅ Not Diseased'}  "
                 f"— Disease Risk: {prob_rf*100:.1f}%")
        fig, sv = shap_waterfall_fig(patient_df, title)
        st.pyplot(fig)
        plt.close(fig)

    # ── Top drivers in plain English ──
    shap_vals    = sv[0].values[:, 1]
    top_pos_idx  = np.argsort(shap_vals)[::-1][:3]
    top_neg_idx  = np.argsort(shap_vals)[:3]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("##### ↑ Factors that increased risk")
        for i in top_pos_idx:
            if shap_vals[i] > 0:
                st.markdown(f"- **{feature_names[i]}** &nbsp; "
                            f"<span style='color:#d9534f'>+{shap_vals[i]:.3f}</span>",
                            unsafe_allow_html=True)
    with col_b:
        st.markdown("##### ↓ Factors that decreased risk")
        for i in top_neg_idx:
            if shap_vals[i] < 0:
                st.markdown(f"- **{feature_names[i]}** &nbsp; "
                            f"<span style='color:#5bc0de'>{shap_vals[i]:.3f}</span>",
                            unsafe_allow_html=True)

    st.divider()

    # ── Reference ranges ──
    with st.expander("📋 Clinical Reference Ranges"):
        st.markdown("""
| Measurement | Normal Range | This Patient | Status |
|:------------|:------------|:-------------|:-------|
| Glucose (fasting) | 70–99 mg/dL | {g} mg/dL | {gs} |
| Cholesterol | < 200 mg/dL | {c} mg/dL | {cs} |
| Systolic BP | < 120 mmHg | {s} mmHg | {ss} |
| Diastolic BP | < 80 mmHg | {d} mmHg | {ds} |
| BMI | 18.5–24.9 | {b} | {bs} |
""".format(
            g=glucose,
            gs="✅ Normal" if glucose < 100 else ("⚠️ Pre-diabetic" if glucose < 126 else "🔴 High"),
            c=cholesterol,
            cs="✅ Normal" if cholesterol < 200 else ("⚠️ Borderline" if cholesterol < 240 else "🔴 High"),
            s=sys_bp,
            ss="✅ Normal" if sys_bp < 120 else ("⚠️ Elevated" if sys_bp < 130 else "🔴 High"),
            d=dia_bp,
            ds="✅ Normal" if dia_bp < 80 else ("⚠️ Elevated" if dia_bp < 90 else "🔴 High"),
            b=round(bmi, 1),
            bs=("🔵 Underweight" if bmi < 18.5 else
                "✅ Normal" if bmi < 25 else
                ("⚠️ Overweight" if bmi < 30 else "🔴 Obese")),
        ))

else:
    # ── Landing state ──
    st.info("👈  Fill in the patient details in the sidebar and click **Predict & Explain**.")

    st.markdown("""
    ### How this app works

    | Step | What happens |
    |:-----|:-------------|
    | **1. Enter details** | Fill in the patient's clinical measurements and lifestyle factors |
    | **2. Predict** | Two models (Logistic Regression + Random Forest) estimate disease probability |
    | **3. Explain** | SHAP breaks down exactly which factors drove the prediction and by how much |

    ### About the models
    - **Logistic Regression** — simple, interpretable baseline
    - **Random Forest** — 200-tree ensemble, higher accuracy, used for the main prediction
    - **SHAP** — explains any individual prediction in plain terms

    > ⚠️ *This tool is for educational and demonstration purposes only.
    > It is not a medical diagnostic device and should not replace clinical judgement.*
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built with Streamlit · scikit-learn · SHAP &nbsp;|&nbsp; "
    "Disease Prediction ML Project"
)
