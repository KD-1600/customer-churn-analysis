import streamlit as st
import pandas as pd
import plotly.express as px

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Customer Churn Analysis",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/Telco-Customer-Churn.csv")

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    return df


df = load_data()

# ---------------- TITLE ----------------

st.title("📊 Telecom Customer Churn Analysis")

st.markdown(
    "An interactive dashboard to analyze customer churn "
    "patterns and identify business insights."
)

st.divider()

# ---------------- SIDEBAR FILTERS ----------------

st.sidebar.header("Dashboard Filters")

contract_options = ["All"] + sorted(df["Contract"].dropna().unique().tolist())

selected_contract = st.sidebar.selectbox(
    "Select Contract Type",
    contract_options
)

internet_options = ["All"] + sorted(
    df["InternetService"].dropna().unique().tolist()
)

selected_internet = st.sidebar.selectbox(
    "Select Internet Service",
    internet_options
)

filtered_df = df.copy()

if selected_contract != "All":
    filtered_df = filtered_df[
        filtered_df["Contract"] == selected_contract
    ]

if selected_internet != "All":
    filtered_df = filtered_df[
        filtered_df["InternetService"] == selected_internet
    ]

# ---------------- KPI METRICS ----------------

total_customers = len(filtered_df)

churned_customers = (
    filtered_df["Churn"].astype(str).str.strip().str.lower() == "yes"
).sum()

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

avg_monthly_charges = filtered_df["MonthlyCharges"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned_customers:,}")
col3.metric("Churn Rate", f"{churn_rate:.2f}%")
col4.metric("Avg Monthly Charges", f"${avg_monthly_charges:.2f}")

st.divider()

# ---------------- CHURN DISTRIBUTION ----------------

st.subheader("Customer Churn Distribution")

col1, col2 = st.columns(2)

with col1:
    churn_counts = filtered_df["Churn"].value_counts().reset_index()
    churn_counts.columns = ["Churn Status", "Customers"]

    fig = px.pie(
        churn_counts,
        names="Churn Status",
        values="Customers",
        hole=0.45,
        title="Churn vs Retained Customers"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:
    contract_churn = (
        filtered_df.groupby(["Contract", "Churn"])
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        contract_churn,
        x="Contract",
        y="Customers",
        color="Churn",
        barmode="group",
        title="Churn by Contract Type"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- PAYMENT ANALYSIS ----------------

st.subheader("Payment and Internet Service Analysis")

col1, col2 = st.columns(2)

with col1:
    payment_churn = (
        filtered_df.groupby(["PaymentMethod", "Churn"])
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        payment_churn,
        x="PaymentMethod",
        y="Customers",
        color="Churn",
        title="Churn by Payment Method"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:
    internet_churn = (
        filtered_df.groupby(["InternetService", "Churn"])
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        internet_churn,
        x="InternetService",
        y="Customers",
        color="Churn",
        barmode="group",
        title="Churn by Internet Service"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- TENURE ANALYSIS ----------------

st.subheader("Customer Tenure Analysis")

fig = px.histogram(
    filtered_df,
    x="tenure",
    color="Churn",
    nbins=30,
    title="Customer Churn by Tenure",
    labels={"tenure": "Tenure (Months)"}
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- MONTHLY CHARGES ----------------

st.subheader("Monthly Charges Analysis")

fig = px.box(
    filtered_df,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Monthly Charges vs Churn"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- DATA TABLE ----------------

st.subheader("Customer Data Explorer")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)

# ---------------- DOWNLOAD DATA ----------------

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Customer Data",
    data=csv,
    file_name="filtered_customer_churn.csv",
    mime="text/csv"
)

st.divider()

st.caption("Telecom Customer Churn Analysis | Built with Python, Pandas, Plotly and Streamlit")