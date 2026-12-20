
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FinGuard | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# OBSIDIAN GOLD THEME
# =========================================================

GOLD = "#D4AF37"
LIGHT_GOLD = "#F4D06F"
GREEN = "#84A98C"
RED = "#E56B6F"
BLUE = "#7CA6C9"
PURPLE = "#A78BFA"

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* ---------------- GLOBAL BACKGROUND ---------------- */

.stApp {
    background-color: #171717;
    color: #F5F5F5;
}

[data-testid="stHeader"] {
    background-color: rgba(23, 23, 23, 0.95);
}

[data-testid="stMain"] {
    background-color: #171717;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* ---------------- SIDEBAR ---------------- */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #302719 0%,
        #211B0E 50%,
        #111113 100%
    );
    border-right: 1px solid #5B4922;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D6D0C3;
}

[data-testid="stSidebar"] h1 {
    color: #F4D06F !important;
    font-size: 29px !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
}

[data-testid="stSidebar"] h3 {
    color: #F4D06F !important;
    font-size: 16px !important;
}

[data-testid="stSidebar"] hr {
    border-color: #5B4922;
}

/* ---------------- SIDEBAR BUTTONS ---------------- */

[data-testid="stSidebar"] .stButton button {
    border-radius: 9px;
    border: 1px solid #5C4A27;
    background-color: rgba(255,255,255,0.04);
    color: #E8DFC8;
    font-weight: 600;
    min-height: 45px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] .stButton button:hover {
    background-color: #493A1F;
    border-color: #D4AF37;
    color: #F4D06F;
}

[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(
        90deg,
        #D4AF37,
        #A98528
    );
    border: 1px solid #F4D06F;
    color: #171717;
    font-weight: 800;
}

/* ---------------- HEADINGS ---------------- */

h1, h2, h3 {
    color: #F4D06F !important;
    font-weight: 700 !important;
}

h1 {
    letter-spacing: -0.5px;
}

h2, h3 {
    letter-spacing: 0.2px;
}

p, label, li {
    color: #D5D5D5;
}

/* ---------------- DIVIDERS ---------------- */

hr {
    border-color: #39352A;
}

/* ---------------- KPI METRIC CARDS ---------------- */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #292929,
        #202020
    );
    border: 1px solid #49402B;
    padding: 20px 20px;
    border-radius: 13px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.22);
    min-height: 115px;
    transition: all 0.2s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #D4AF37;
    transform: translateY(-2px);
}

[data-testid="stMetricLabel"] {
    color: #BDB7A8 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #F4D06F !important;
    font-size: 27px !important;
    font-weight: 800 !important;
}

[data-testid="stMetricDelta"] {
    color: #84A98C !important;
}

/* ---------------- BUTTONS ---------------- */

.stButton button,
.stFormSubmitButton button {
    border-radius: 9px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton button[kind="primary"],
.stFormSubmitButton button[kind="primary"] {
    background: linear-gradient(
        90deg,
        #D4AF37,
        #B38D2C
    );
    border: 1px solid #F4D06F;
    color: #171717;
}

.stButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover {
    background: #F4D06F;
    color: #171717;
    border-color: #F4D06F;
}

/* ---------------- INPUT FIELDS ---------------- */

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTimeInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background-color: #252525 !important;
    color: #F5F5F5 !important;
    border-color: #51452B !important;
    border-radius: 8px !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #292929 !important;
}

[data-baseweb="menu"] li {
    color: #F5F5F5 !important;
}

.stMultiSelect [data-baseweb="tag"] {
    background-color: #806622 !important;
    color: white !important;
}

/* ---------------- FORM CONTAINERS ---------------- */

[data-testid="stForm"] {
    background-color: #202020;
    border: 1px solid #51452B;
    border-radius: 14px;
    padding: 25px;
}

/* ---------------- DATAFRAME ---------------- */

[data-testid="stDataFrame"] {
    border: 1px solid #49402B;
    border-radius: 10px;
    overflow: hidden;
}

/* ---------------- EXPANDERS ---------------- */

[data-testid="stExpander"] {
    background-color: #222222;
    border: 1px solid #49402B;
    border-radius: 10px;
}

/* ---------------- ALERTS ---------------- */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* ---------------- PROGRESS BAR ---------------- */

.stProgress > div > div > div {
    background-color: #D4AF37;
}

/* ---------------- CAPTIONS ---------------- */

.stCaption {
    color: #999999 !important;
}

/* ---------------- FOOTER ---------------- */

.footer-line {
    border-top: 1px solid #51452B;
    margin-top: 35px;
    padding-top: 20px;
}

/* ---------------- SCROLLBAR ---------------- */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #171717;
}

::-webkit-scrollbar-thumb {
    background: #705A27;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #D4AF37;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CHART THEME
# =========================================================

plt.rcParams.update({
    "figure.facecolor": "#252525",
    "axes.facecolor": "#252525",
    "axes.edgecolor": "#51452B",
    "axes.labelcolor": "#D5D5D5",
    "text.color": "#F5F5F5",
    "xtick.color": "#D5D5D5",
    "ytick.color": "#D5D5D5",
    "grid.color": "#414141",
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.titlesize": 12
})

sns.set_theme(style="darkgrid")


def style_chart(ax):
    ax.set_facecolor("#252525")
    ax.tick_params(colors="#D5D5D5")
    ax.xaxis.label.set_color("#D5D5D5")
    ax.yaxis.label.set_color("#D5D5D5")
    ax.title.set_color("#F4D06F")
    ax.grid(color="#414141", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_color("#51452B")


# =========================================================
# LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():

    df = pd.read_csv("financial_fraud_detection_dataset.csv")

    if "Transaction_Date" in df.columns:
        df["Transaction_Date"] = pd.to_datetime(
            df["Transaction_Date"],
            dayfirst=True,
            errors="coerce"
        )

    return df


@st.cache_resource
def load_model_artifacts():

    model = joblib.load("model_pipeline.joblib")
    feature_info = joblib.load("feature_info.joblib")

    return model, feature_info


# =========================================================
# ERROR HANDLING
# =========================================================

try:

    df = load_data()
    model, feature_info = load_model_artifacts()

except FileNotFoundError as e:

    st.error(f"Required project file not found: {e.filename}")

    st.info(
        "Keep app.py, the dataset CSV, model_pipeline.joblib "
        "and feature_info.joblib in the same project folder."
    )

    st.stop()

except Exception as e:

    st.error(f"Unable to load project files: {e}")
    st.stop()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def show_footer():

    st.markdown('<div class="footer-line">', unsafe_allow_html=True)

    st.markdown(
        "**🛡️ FinGuard** | Intelligent Financial Fraud Detection System"
    )

    st.caption("Machine Learning Based Transaction Analysis")

    st.caption("© 2026 FinGuard")

    st.markdown("</div>", unsafe_allow_html=True)


def get_fraud_rate(data):

    if len(data) == 0:
        return 0

    return data["Fraudulent"].mean() * 100


def get_probability(prediction_data):

    probabilities = model.predict_proba(prediction_data)[0]

    classes = list(model.classes_)

    if 1 in classes:
        fraud_index = classes.index(1)
        return float(probabilities[fraud_index])

    return 0.0


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"


with st.sidebar:

    st.markdown("# 🛡️ FinGuard")

    st.caption("FINANCIAL SECURITY INTELLIGENCE")

    st.divider()

    st.markdown("### NAVIGATION")

    if st.button(
        "📊  Dashboard",
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.current_page == "Dashboard"
            else "secondary"
        )
    ):
        st.session_state.current_page = "Dashboard"
        st.rerun()

    if st.button(
        "🔍  Fraud Prediction",
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.current_page == "Fraud Prediction"
            else "secondary"
        )
    ):
        st.session_state.current_page = "Fraud Prediction"
        st.rerun()

    if st.button(
        "💡  Model Insights",
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.current_page == "Model Insights"
            else "secondary"
        )
    ):
        st.session_state.current_page = "Model Insights"
        st.rerun()

    st.divider()

    st.caption("PROJECT INFORMATION")

    st.write("**Project:** FinGuard")
    st.write("**Algorithm:** Random Forest")
    st.write("**Application:** Streamlit")

    st.divider()

    st.caption("Machine Learning Based Fraud Detection")


# =========================================================
# PAGE 1: DASHBOARD
# =========================================================

if st.session_state.current_page == "Dashboard":

    st.title("🛡️ FinGuard Dashboard")

    st.write(
        "Financial transaction monitoring and fraud analytics."
    )

    st.caption(
        "Explore transaction behaviour, identify fraud patterns "
        "and analyse financial activity."
    )

    st.divider()

    # KPI CALCULATIONS

    total_transactions = len(df)

    total_fraud = int(df["Fraudulent"].sum())

    legitimate_transactions = (
        total_transactions - total_fraud
    )

    fraud_rate = get_fraud_rate(df)

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "TOTAL TRANSACTIONS",
        f"{total_transactions:,}"
    )

    col2.metric(
        "FRAUDULENT TRANSACTIONS",
        f"{total_fraud:,}"
    )

    col3.metric(
        "LEGITIMATE TRANSACTIONS",
        f"{legitimate_transactions:,}"
    )

    col4.metric(
        "FRAUD RATE",
        f"{fraud_rate:.2f}%"
    )

    st.divider()

    # DATA FILTERS

    st.subheader("Transaction Analysis")

    filtered_df = df.copy()

    if "Merchant_Category" in df.columns:

        categories = sorted(
            df["Merchant_Category"].dropna().unique().tolist()
        )

        selected_categories = st.multiselect(
            "Filter by Merchant Category",
            categories,
            default=categories
        )

        filtered_df = filtered_df[
            filtered_df["Merchant_Category"].isin(
                selected_categories
            )
        ]

    st.caption(
        f"Displaying {len(filtered_df):,} transactions after filtering."
    )

    st.divider()

    # FRAUD DISTRIBUTION AND MERCHANT ANALYSIS

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Fraud Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.countplot(
            data=filtered_df,
            x="Fraudulent",
            hue="Fraudulent",
            palette={
                0: GREEN,
                1: RED
            },
            legend=False,
            ax=ax
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Legitimate", "Fraudulent"])
        ax.set_xlabel("Transaction Type")
        ax.set_ylabel("Number of Transactions")
        ax.set_title("Legitimate vs Fraudulent Transactions")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:

        st.subheader("Fraud by Merchant Category")

        if "Merchant_Category" in filtered_df.columns:

            merchant_fraud = (
                filtered_df.groupby("Merchant_Category")[
                    "Fraudulent"
                ].mean() * 100
            ).sort_values(ascending=False)

            fig, ax = plt.subplots(figsize=(7, 4))

            merchant_fraud.plot(
                kind="bar",
                color=GOLD,
                ax=ax
            )

            ax.set_ylabel("Fraud Rate (%)")
            ax.set_xlabel("Merchant Category")
            ax.set_title("Fraud Rate by Merchant")

            plt.xticks(rotation=35, ha="right")

            style_chart(ax)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.divider()

    # TRANSACTION AMOUNT ANALYSIS

    st.subheader("Transaction Amount Analysis")

    if "Transaction_Amount" in filtered_df.columns:

        fig, ax = plt.subplots(figsize=(11, 4))

        sns.histplot(
            data=filtered_df,
            x="Transaction_Amount",
            hue="Fraudulent",
            bins=30,
            kde=True,
            palette={
                0: GREEN,
                1: RED
            },
            ax=ax
        )

        ax.set_title(
            "Transaction Amount Distribution by Fraud Status"
        )

        ax.set_xlabel("Transaction Amount")
        ax.set_ylabel("Frequency")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()

    # PAYMENT AND INTERNATIONAL ANALYSIS

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Transactions by Payment Method")

        if "Payment_Method" in filtered_df.columns:

            payment_counts = filtered_df[
                "Payment_Method"
            ].value_counts()

            fig, ax = plt.subplots(figsize=(7, 4))

            payment_counts.plot(
                kind="bar",
                color=GOLD,
                ax=ax
            )

            ax.set_xlabel("Payment Method")
            ax.set_ylabel("Transaction Count")
            ax.set_title("Payment Method Distribution")

            plt.xticks(rotation=30, ha="right")

            style_chart(ax)

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with col2:

        st.subheader("International Transactions")

        if "Is_International" in filtered_df.columns:

            international = filtered_df[
                "Is_International"
            ].value_counts().sort_index()

            labels = [
                "Domestic" if value == 0 else "International"
                for value in international.index
            ]

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.pie(
                international.values,
                labels=labels,
                autopct="%1.1f%%",
                startangle=90,
                colors=[GREEN, GOLD][:len(international)],
                textprops={"color": "white"},
                wedgeprops={
                    "edgecolor": "#252525",
                    "linewidth": 2
                }
            )

            ax.set_title("Domestic vs International")
            fig.patch.set_facecolor("#252525")

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.divider()

    # DATA PREVIEW

    st.subheader("Transaction Dataset Preview")

    st.caption("Sample records from the financial transaction dataset.")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True,
        hide_index=True
    )

    show_footer()


# =========================================================
# PAGE 2: FRAUD PREDICTION
# =========================================================

elif st.session_state.current_page == "Fraud Prediction":

    st.title("🔍 Fraud Prediction")

    st.write(
        "Analyse a financial transaction using the trained "
        "Random Forest classification model."
    )

    st.caption(
        "Enter transaction details to generate a fraud prediction."
    )

    st.divider()

    cat_options = feature_info["cat_options"]

    with st.form("prediction_form"):

        st.subheader("Transaction Details")

        st.caption(
            "Provide the transaction information below."
        )

        col1, col2 = st.columns(2)

        with col1:

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

            category = st.selectbox(
                "Merchant Category",
                cat_options["Merchant_Category"]
            )

            payment = st.selectbox(
                "Payment Method",
                cat_options["Payment_Method"]
            )

            device = st.selectbox(
                "Device Type",
                cat_options["Device_Type"]
            )

            location = st.selectbox(
                "Location",
                cat_options["Location"]
            )

            suspicious = st.selectbox(
                "Suspicious Keyword",
                cat_options["Suspicious_Keyword"]
            )

        with col2:

            is_intl = st.selectbox(
                "International Transaction?",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x == 1 else "No"
                )
            )

            prev_tx = st.number_input(
                "Previous Transactions",
                min_value=0,
                value=10,
                step=1
            )

            avg_spend = st.number_input(
                "Average Spend",
                min_value=0.0,
                value=250.0,
                step=10.0
            )

            acc_age = st.number_input(
                "Account Age (Days)",
                min_value=0,
                value=365,
                step=1
            )

            tx_date = st.date_input(
                "Transaction Date",
                value=datetime.now().date()
            )

            tx_time = st.time_input(
                "Transaction Time",
                value=datetime.now().time().replace(
                    second=0,
                    microsecond=0
                )
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍  ANALYSE TRANSACTION",
            use_container_width=True,
            type="primary"
        )

    # PREDICTION RESULT

    if submitted:

        transaction_datetime = datetime.combine(
            tx_date,
            tx_time
        )

        input_df = pd.DataFrame([{

            "Transaction_Amount": amount,

            "Merchant_Category": category,

            "Payment_Method": payment,

            "Device_Type": device,

            "Location": location,

            "Is_International": is_intl,

            "Previous_Transactions": prev_tx,

            "Average_Spend": avg_spend,

            "Account_Age_Days": acc_age,

            "Suspicious_Keyword": suspicious,

            "Hour": transaction_datetime.hour,

            "DayOfWeek": transaction_datetime.weekday()

        }])

        try:

            with st.spinner(
                "Analysing transaction using the ML model..."
            ):

                fraud_probability = get_probability(input_df)

                # Apply the selected decision threshold of 0.30
                threshold = 0.30
                prediction = int(fraud_probability >= threshold)

            st.divider()

            st.subheader("Prediction Result")
            st.caption("Decision Threshold: 30%")

            if prediction == 1:

                st.error(
                    "🚨 Potential Fraudulent Transaction Detected"
                )

                st.metric(
                    "Fraud Probability",
                    f"{fraud_probability:.2%}"
                )

                st.progress(
                    min(max(fraud_probability, 0.0), 1.0)
                )

                st.warning(
                    "This transaction has been classified as "
                    "potentially fraudulent by the trained model. "
                    "Further verification is recommended."
                )

            else:

                st.success(
                    "✅ Transaction Classified as Legitimate"
                )

                st.metric(
                    "Fraud Probability",
                    f"{fraud_probability:.2%}"
                )

                st.progress(
                    min(max(fraud_probability, 0.0), 1.0)
                )

                st.info(
                    "The model classifies this transaction as "
                    "legitimate. This does not guarantee that "
                    "the transaction is risk-free."
                )

            with st.expander("View Transaction Details"):

                st.dataframe(
                    input_df,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )

    show_footer()


# =========================================================
# PAGE 3: MODEL INSIGHTS
# =========================================================

elif st.session_state.current_page == "Model Insights":

    st.title("💡 Model Insights")

    st.write(
        "Explore the machine learning model and understand "
        "which transaction features contribute most to "
        "fraud classification."
    )

    st.caption(
        "Understand the model structure and its feature importance."
    )

    st.divider()

    st.subheader("Machine Learning Model")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "ALGORITHM",
            "Random Forest"
        )

    with col2:

        st.metric(
            "MODEL TYPE",
            "Classification"
        )

    st.info(
        "FinGuard uses a trained Random Forest classification "
        "pipeline to identify potentially fraudulent transactions "
        "based on transaction-related features."
    )

    st.divider()

    # FEATURE IMPORTANCE

    st.subheader("Feature Importance")

    try:

        classifier = model.named_steps["classifier"]

        preprocessor = model.named_steps["preprocessor"]

        categorical_features = (
            preprocessor
            .named_transformers_["cat"]
            .get_feature_names_out(
                feature_info["cat_cols"]
            )
        )

        numerical_features = np.array(
            feature_info["num_cols"]
        )

        feature_names = np.concatenate([
            numerical_features,
            categorical_features
        ])

        importances = classifier.feature_importances_

        if len(feature_names) != len(importances):

            raise ValueError(
                "Feature names and model importance values "
                "do not have matching lengths."
            )

        feature_importance_df = pd.DataFrame({

            "Feature": feature_names,

            "Importance": importances

        })

        feature_importance_df = (
            feature_importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.barplot(
            data=feature_importance_df,
            x="Importance",
            y="Feature",
            color=GOLD,
            ax=ax
        )

        ax.set_title(
            "Top 15 Most Important Features"
        )

        ax.set_xlabel("Feature Importance")
        ax.set_ylabel("Features")

        style_chart(ax)

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.divider()

        st.subheader("Feature Importance Table")

        st.dataframe(
            feature_importance_df,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Higher feature importance indicates that the "
            "model relies more heavily on that feature when "
            "making predictions. Feature importance does not "
            "show whether a feature increases or decreases "
            "fraud probability."
        )

    except Exception as e:

        st.warning(
            f"Unable to display feature importance: {e}"
        )

    st.divider()

    # MODEL EXPLANATION

    st.subheader("How FinGuard Works")

    st.markdown(
        """
        **01 — Transaction Input**

        User enters the financial transaction details.

        **02 — Data Processing**

        The saved preprocessing pipeline transforms the input
        into the format required by the model.

        **03 — Fraud Classification**

        The Random Forest model analyses the transaction
        and predicts its class.

        **04 — Prediction Output**

        FinGuard displays the predicted transaction category
        and estimated fraud probability.
        """
    )

    show_footer()
