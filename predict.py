import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
import pickle
import io
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #6C3FC5;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-box {
        background: #f0ebff;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        text-align: center;
        border-left: 4px solid #6C3FC5;
    }
    .churn-yes {
        background: #ffe4e4;
        border-left: 4px solid #e53e3e;
        border-radius: 12px;
        padding: 1.2rem;
        font-size: 1.2rem;
        font-weight: 600;
        color: #c53030;
        text-align: center;
    }
    .churn-no {
        background: #e6f9f0;
        border-left: 4px solid #38a169;
        border-radius: 12px;
        padding: 1.2rem;
        font-size: 1.2rem;
        font-weight: 600;
        color: #276749;
        text-align: center;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #2d3748;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.4rem;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📡 Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload the Telco Customer Churn dataset · Explore · Train · Predict</p>', unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────
for key in ["df", "df_encoded", "model", "encoders", "feature_names", "trained"]:
    if key not in st.session_state:
        st.session_state[key] = None
st.session_state.setdefault("trained", False)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    st.divider()
    model_choice = st.selectbox("Model", ["Random Forest", "Decision Tree", "XGBoost"])
    test_size = st.slider("Test split size", 0.1, 0.4, 0.2, 0.05)
    use_smote = st.toggle("Apply SMOTE (balance classes)", value=True)
    st.divider()
    train_btn = st.button("🚀 Train Model", type="primary", use_container_width=True)

# ─── Load data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_clean(file):
    df = pd.read_csv(file)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    df["TotalCharges"] = df["TotalCharges"].replace({" ": "0.0"}).astype(float)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df

if uploaded:
    st.session_state.df = load_and_clean(uploaded)
    df = st.session_state.df

    # ─── Tabs ─────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 EDA", "🏋️ Training", "🔮 Predict"])

    # ══════════════════════════════════════════════
    # TAB 1 — Overview
    # ══════════════════════════════════════════════
    with tab1:
        st.markdown('<p class="section-title">Dataset Overview</p>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{df.shape[0]:,}")
        c2.metric("Features", df.shape[1] - 1)
        churn_rate = df["Churn"].mean() * 100
        c3.metric("Churn Rate", f"{churn_rate:.1f}%")
        c4.metric("Non-Churn Rate", f"{100 - churn_rate:.1f}%")

        st.markdown('<p class="section-title">Sample Data</p>', unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<p class="section-title">Data Types</p>', unsafe_allow_html=True)
            st.dataframe(df.dtypes.rename("dtype").reset_index().rename(columns={"index": "Column"}), use_container_width=True)
        with col_b:
            st.markdown('<p class="section-title">Missing Values</p>', unsafe_allow_html=True)
            missing = df.isnull().sum().rename("Missing").reset_index().rename(columns={"index": "Column"})
            st.dataframe(missing, use_container_width=True)

    # ══════════════════════════════════════════════
    # TAB 2 — EDA
    # ══════════════════════════════════════════════
    with tab2:
        st.markdown('<p class="section-title">Churn Distribution</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 3))
        counts = df["Churn"].value_counts()
        ax.pie(counts, labels=["No Churn", "Churn"], autopct="%1.1f%%",
               colors=["#6C3FC5", "#e53e3e"], startangle=90, textprops={"fontsize": 10})
        ax.set_title("Churn vs No-Churn")
        st.pyplot(fig, use_container_width=False)

        st.markdown('<p class="section-title">Numerical Feature Distributions</p>', unsafe_allow_html=True)
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        fig2, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, col in zip(axes, num_cols):
            sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax,
                         palette={0: "#6C3FC5", 1: "#e53e3e"}, alpha=0.6)
            ax.set_title(col)
            ax.set_xlabel("")
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)

        st.markdown('<p class="section-title">Correlation Heatmap</p>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.heatmap(df[num_cols + ["Churn"]].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax3)
        ax3.set_title("Correlation Heatmap")
        st.pyplot(fig3, use_container_width=False)

        st.markdown('<p class="section-title">Categorical Feature vs Churn</p>', unsafe_allow_html=True)
        cat_cols = [c for c in df.select_dtypes(include="object").columns]
        if cat_cols:
            selected_cat = st.selectbox("Choose a categorical column", cat_cols)
            fig4, ax4 = plt.subplots(figsize=(7, 3.5))
            churn_pct = df.groupby(selected_cat)["Churn"].mean().reset_index()
            sns.barplot(data=churn_pct, x=selected_cat, y="Churn", palette="Purples_d", ax=ax4)
            ax4.set_title(f"Churn Rate by {selected_cat}")
            ax4.set_ylabel("Churn Rate")
            ax4.tick_params(axis="x", rotation=30)
            st.pyplot(fig4, use_container_width=True)

    # ══════════════════════════════════════════════
    # TAB 3 — Training
    # ══════════════════════════════════════════════
    with tab3:
        if train_btn:
            with st.spinner("Preprocessing and training…"):
                df_enc = df.copy()
                object_columns = df_enc.select_dtypes(include="object").columns
                encoders = {}
                for col in object_columns:
                    le = LabelEncoder()
                    df_enc[col] = le.fit_transform(df_enc[col])
                    encoders[col] = le

                X = df_enc.drop(columns=["Churn"])
                y = df_enc["Churn"]
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )

                if use_smote:
                    smote = SMOTE(random_state=42)
                    X_train, y_train = smote.fit_resample(X_train, y_train)

                model_map = {
                    "Random Forest": RandomForestClassifier(random_state=42),
                    "Decision Tree": DecisionTreeClassifier(random_state=42),
                    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
                }
                model = model_map[model_choice]
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
                cm = confusion_matrix(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True)

                st.session_state.model = model
                st.session_state.encoders = encoders
                st.session_state.feature_names = X.columns.tolist()
                st.session_state.df_encoded = df_enc
                st.session_state.trained = True

            st.success(f"✅ {model_choice} trained successfully!")

            m1, m2, m3 = st.columns(3)
            m1.metric("Accuracy", f"{acc*100:.2f}%")
            m2.metric("Precision (Churn)", f"{report['1']['precision']*100:.1f}%")
            m3.metric("Recall (Churn)", f"{report['1']['recall']*100:.1f}%")

            col_cm, col_fi = st.columns(2)
            with col_cm:
                st.markdown('<p class="section-title">Confusion Matrix</p>', unsafe_allow_html=True)
                fig_cm, ax_cm = plt.subplots(figsize=(4, 3.5))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                            xticklabels=["No Churn", "Churn"],
                            yticklabels=["No Churn", "Churn"], ax=ax_cm)
                ax_cm.set_xlabel("Predicted")
                ax_cm.set_ylabel("Actual")
                st.pyplot(fig_cm, use_container_width=True)

            with col_fi:
                if hasattr(model, "feature_importances_"):
                    st.markdown('<p class="section-title">Top 10 Feature Importances</p>', unsafe_allow_html=True)
                    imp_df = pd.DataFrame({
                        "Feature": X.columns,
                        "Importance": model.feature_importances_
                    }).sort_values("Importance", ascending=False).head(10)
                    fig_fi, ax_fi = plt.subplots(figsize=(5, 3.5))
                    sns.barplot(data=imp_df, x="Importance", y="Feature", palette="Purples_r", ax=ax_fi)
                    ax_fi.set_title("Feature Importances")
                    st.pyplot(fig_fi, use_container_width=True)

            st.markdown('<p class="section-title">Classification Report</p>', unsafe_allow_html=True)
            report_df = pd.DataFrame(report).transpose().round(3)
            st.dataframe(report_df, use_container_width=True)

            # Save model download
            buf = io.BytesIO()
            pickle.dump({"model": model, "encoders": encoders, "feature_names": X.columns.tolist()}, buf)
            buf.seek(0)
            st.download_button("⬇️ Download Trained Model (.pkl)", buf, file_name="churn_model.pkl")

        elif not st.session_state.trained:
            st.info("👈 Configure settings in the sidebar and click **Train Model** to begin.")
        else:
            st.info("Model already trained. Reconfigure and click **Train Model** to retrain.")

    # ══════════════════════════════════════════════
    # TAB 4 — Predict
    # ══════════════════════════════════════════════
    with tab4:
        if not st.session_state.trained:
            st.warning("⚠️ Please train the model first (go to the Training tab).")
        else:
            st.markdown('<p class="section-title">Enter Customer Details</p>', unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)

            with col1:
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior = st.selectbox("Senior Citizen", [0, 1])
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                tenure = st.number_input("Tenure (months)", 0, 72, 12)
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

            with col2:
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
                device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

            with col3:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])
                monthly = st.number_input("Monthly Charges ($)", 0.0, 150.0, 29.85)
                total = st.number_input("Total Charges ($)", 0.0, 10000.0, 29.85)

            if st.button("🔮 Predict Churn", type="primary"):
                input_data = {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                }

                input_df = pd.DataFrame([input_data])
                encoders = st.session_state.encoders

                try:
                    for col, enc in encoders.items():
                        if col in input_df.columns:
                            input_df[col] = enc.transform(input_df[col])

                    model = st.session_state.model
                    prediction = model.predict(input_df)[0]
                    prob = model.predict_proba(input_df)[0]

                    st.markdown("---")
                    if prediction == 1:
                        st.markdown(f'<div class="churn-yes">⚠️ This customer is likely to CHURN<br><small>Churn probability: {prob[1]*100:.1f}%</small></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="churn-no">✅ This customer is likely to STAY<br><small>Retention probability: {prob[0]*100:.1f}%</small></div>', unsafe_allow_html=True)

                    st.markdown("### Prediction Probabilities")
                    fig_prob, ax_prob = plt.subplots(figsize=(5, 2))
                    bars = ax_prob.barh(["No Churn", "Churn"], [prob[0], prob[1]],
                                        color=["#6C3FC5", "#e53e3e"])
                    ax_prob.set_xlim(0, 1)
                    for bar, p in zip(bars, [prob[0], prob[1]]):
                        ax_prob.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                                     f"{p*100:.1f}%", va="center", fontsize=11)
                    ax_prob.set_xlabel("Probability")
                    ax_prob.set_title("Churn Prediction Probabilities")
                    st.pyplot(fig_prob, use_container_width=False)

                except Exception as e:
                    st.error(f"Prediction error: {e}")

else:
    st.info("👆 Please upload the **Telco Customer Churn CSV** dataset using the sidebar to get started.")
    st.markdown("""
    ### What this app does
    - **Overview** — dataset shape, sample rows, missing values
    - **EDA** — churn distribution, numerical histograms, correlation heatmap, categorical breakdowns
    - **Training** — train Random Forest / Decision Tree / XGBoost with optional SMOTE oversampling, view metrics, confusion matrix, feature importances, and download the model
    - **Predict** — fill in a customer profile and get an instant churn prediction with probability bars

    Dataset: [Telco Customer Churn (IBM Sample)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
    """)