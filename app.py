import mlflow.sklearn
import pandas as pd
import streamlit as st
import os
# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Bad Debt Valuation (Excel)",
    page_icon="💳",
    layout="wide",
)

# Update these paths to match your local environment
# MODEL_PATH = r"D:\AI-John-Course\ML_BadDebtPrediction\mlruns\1\models\m-d7c87fc6f1e1449ab15cc8a696475ffb\artifacts"
# EXCEL_FILE_PATH = r"D:\AI-John-Course\ML_BadDebtPrediction\output\Split_Excel\Combination_1.xlsx"

MODEL_PATH = os.getenv("MODEL_PATH", "model")
EXCEL_FILE_PATH = os.getenv("EXCEL_FILE_PATH", "Customers.xlsx")

EXCEL_SHEET_NAME = 0  # Sheet name or index (0 = first sheet)
CUSTOMER_ID_COL = "Customer"

# ---------------------------------------------------------
# 2. LOAD MLFLOW PIPELINE & EXCEL DATA (CACHED)
# ---------------------------------------------------------
@st.cache_resource
def load_trained_model(path):
    return mlflow.sklearn.load_model(path)

@st.cache_data
def load_customer_excel(file_path, sheet_name):
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df.columns = df.columns.astype(str).str.strip()
    return df

try:
    pipeline = load_trained_model(MODEL_PATH)
    preprocessor = pipeline.named_steps["preprocessor"]
    expected_columns = list(preprocessor.feature_names_in_)
except Exception as e:
    st.error(f"Could not load MLflow model from `{MODEL_PATH}`.\n\nError: {e}")
    st.stop()

try:
    df_customers = load_customer_excel(EXCEL_FILE_PATH, EXCEL_SHEET_NAME)
except Exception as e:
    st.error(f"Could not load Excel file `{EXCEL_FILE_PATH}`.\n\nError: {e}")
    st.stop()

if CUSTOMER_ID_COL not in df_customers.columns:
    st.error(f"Column `{CUSTOMER_ID_COL}` was not found in `{EXCEL_FILE_PATH}`.")
    st.stop()

# ---------------------------------------------------------
# 3. HEADER & THRESHOLD SIDEBAR (DEFAULT = 0.50)
# ---------------------------------------------------------
st.title("💳 Customer Bad Debt Risk Valuation")
st.markdown(
    "Enter a **Customer ID** and click **Evaluate Customer Risk** to view **Raw Risk**, **Risk (0 / 1)**, and **Confidence Score**."
)

st.sidebar.header("Valuation Settings")
threshold = st.sidebar.slider(
    "Risk Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    format="%.2f",
    help="Raw Risk < Threshold → Good Profile (0) | Raw Risk >= Threshold → Bad Profile (1)",
)

if st.sidebar.button("Reload Excel Data"):
    st.cache_data.clear()
    st.rerun()

# ---------------------------------------------------------
# 4. CUSTOMER ID TEXT BOX & SUBMIT BUTTON
# ---------------------------------------------------------
with st.form("customer_lookup_form"):
    search_col1, search_col2 = st.columns([2, 1])

    with search_col1:
        entered_customer_id = st.text_input(
            f"Enter {CUSTOMER_ID_COL}",
            value="",
            placeholder="e.g., 1000001",
        )

    with search_col2:
        st.write("")
        st.write("")
        evaluate_clicked = st.form_submit_button(
            "Evaluate Customer Risk",
            type="primary",
            use_container_width=True,
        )

# Persist the last searched ID across threshold slider adjustments
if evaluate_clicked:
    st.session_state["active_customer_id"] = entered_customer_id.strip()

active_customer_id = st.session_state.get("active_customer_id", "")

# ---------------------------------------------------------
# 5. FETCH CUSTOMER DETAILS & RENDER RESULTS ON BUTTON CLICK
# ---------------------------------------------------------
if active_customer_id:
    # Normalize ID comparison (handles integer vs string IDs cleanly, e.g., 1001 vs '1001')
    excel_ids = (
        df_customers[CUSTOMER_ID_COL]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    clean_search_id = active_customer_id.removesuffix(".0")

    matched_rows = df_customers[excel_ids.str.lower() == clean_search_id.lower()]

    if matched_rows.empty:
        st.warning(f"No customer record found for `{active_customer_id}`.")
        st.stop()

    customer_row = matched_rows.iloc[[0]]

    missing_features = [col for col in expected_columns if col not in customer_row.columns]
    if missing_features:
        st.error(f"Excel file is missing required model columns: {missing_features}")
        st.stop()

    X_customer = customer_row[expected_columns].copy()
    raw_risk = float(pipeline.predict_proba(X_customer)[0][1])

    if raw_risk < threshold:
        risk_flag = 0
        profile_label = "Good Profile"
        confidence_score = (1.0 - raw_risk) * 100.0
        card_bg = "#d4edda"
        card_border = "#28a745"
        text_color = "#155724"
        status_icon = "✅"
        recommendation = "Eligible for EMI / Credit Purchase"
    else:
        risk_flag = 1
        profile_label = "Bad Profile"
        confidence_score = raw_risk * 100.0
        card_bg = "#f8d7da"
        card_border = "#dc3545"
        text_color = "#721c24"
        status_icon = "🚨"
        recommendation = "High Bad Debt Risk — Recommend Full Payment / Higher Down Payment"

    # ---------------------------------------------------------
    # 6. DISPLAY VALUATION CARD & CUSTOMER DETAILS
    # ---------------------------------------------------------
    st.divider()
    st.subheader(f"Customer Valuation Report — {active_customer_id}")

    left_col, right_col = st.columns([1.15, 1.85])

    with left_col:
        st.markdown(
            f"""
            <div style="
                background-color: {card_bg};
                border-left: 6px solid {card_border};
                border-radius: 8px;
                padding: 20px;
                color: {text_color};
                margin-bottom: 16px;
            ">
                <h2 style="margin: 0 0 8px 0; color: {text_color};">
                    {status_icon} {profile_label} (Risk: {risk_flag})
                </h2>
                <p style="margin: 6px 0; font-size: 16px;">
                    <strong>Confidence Score:</strong> {confidence_score:.2f}%
                </p>
                <p style="margin: 6px 0; font-size: 15px;">
                    <strong>Raw Risk Score:</strong> {raw_risk:.4f} (Threshold: {threshold:.2f})
                </p>
                <hr style="border-color: {card_border}; opacity: 0.3; margin: 12px 0;">
                <p style="margin: 0; font-size: 14px;">
                    <strong>Decision:</strong> {recommendation}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk (0 / 1)", f"{risk_flag}")
        m2.metric("Raw Risk", f"{raw_risk:.4f}")
        m3.metric("Confidence", f"{confidence_score:.2f}%")

    with right_col:
        st.write("**Customer Profile Details (Fetched from Excel)**")

        record_series = customer_row.iloc[0]
        summary_rows = [
            {"Field": "Customer ID", "Value": str(active_customer_id)},
            {"Field": "Profile Valuation", "Value": profile_label},
            {"Field": "Risk (0 / 1)", "Value": str(risk_flag)},
            {"Field": "Raw Risk", "Value": f"{raw_risk:.4f}"},
            {"Field": "Threshold", "Value": f"{threshold:.2f}"},
            {"Field": "Confidence Score", "Value": f"{confidence_score:.2f}%"},
        ]

        for col in customer_row.columns:
            if col != CUSTOMER_ID_COL:
                summary_rows.append({"Field": col, "Value": str(record_series[col])})

        details_df = pd.DataFrame(summary_rows)
        st.dataframe(details_df, use_container_width=True, hide_index=True)
elif evaluate_clicked and not active_customer_id:
    st.warning("Please enter a Customer ID before clicking Evaluate.")
