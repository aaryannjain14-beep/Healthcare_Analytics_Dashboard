"""
Healthcare Analytics Dashboard
--------------------------------
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.data_generator import generate_healthcare_data
from utils.sentiment_analysis import add_sentiment_columns

# ----------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Data loading (cached so it's not regenerated on every interaction)
# ----------------------------------------------------------------------
@st.cache_data
def load_data(n_records: int, seed: int) -> pd.DataFrame:
    df = generate_healthcare_data(n_records=n_records, seed=seed)
    df = add_sentiment_columns(df, text_col="feedback")
    return df


# ----------------------------------------------------------------------
# Sidebar — data controls & filters
# ----------------------------------------------------------------------
st.sidebar.title("🏥 Dashboard Controls")

n_records = st.sidebar.slider("Number of patient records", 100, 2000, 500, step=100)
seed = st.sidebar.number_input("Random seed", value=42, step=1)

df = load_data(n_records, seed)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

dept_filter = st.sidebar.multiselect(
    "Department", options=sorted(df["department"].unique()), default=None
)
gender_filter = st.sidebar.multiselect(
    "Gender", options=sorted(df["gender"].unique()), default=None
)
age_range = st.sidebar.slider(
    "Age range", int(df["age"].min()), int(df["age"].max()),
    (int(df["age"].min()), int(df["age"].max()))
)

filtered_df = df.copy()
if dept_filter:
    filtered_df = filtered_df[filtered_df["department"].isin(dept_filter)]
if gender_filter:
    filtered_df = filtered_df[filtered_df["gender"].isin(gender_filter)]
filtered_df = filtered_df[
    (filtered_df["age"] >= age_range[0]) & (filtered_df["age"] <= age_range[1])
]

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data is synthetically generated for demo purposes. "
    "Sentiment scores are produced with TextBlob."
)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🏥 Healthcare Analytics Dashboard")
st.markdown(
    "An interactive dashboard for exploring patient demographics, "
    "treatment outcomes, costs, and patient-feedback sentiment "
    "(analyzed with **TextBlob**), visualized with **Plotly**."
)

if filtered_df.empty:
    st.warning("No records match the current filters. Please adjust them in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Patients", f"{len(filtered_df):,}")
col2.metric("Avg. Age", f"{filtered_df['age'].mean():.1f}")
col3.metric("Avg. Length of Stay", f"{filtered_df['length_of_stay'].mean():.1f} days")
col4.metric("Avg. Treatment Cost", f"${filtered_df['treatment_cost'].mean():,.0f}")
avg_polarity = filtered_df["polarity"].mean()
col5.metric("Avg. Feedback Sentiment", f"{avg_polarity:+.2f}",
            delta="Positive" if avg_polarity > 0 else "Negative")

st.markdown("---")

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "💰 Cost & Outcomes", "💬 Sentiment Analysis (TextBlob)", "🔎 Raw Data"]
)

# --- TAB 1: Overview -----------------------------------------------------
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        dept_counts = filtered_df["department"].value_counts().reset_index()
        dept_counts.columns = ["department", "count"]
        fig = px.bar(
            dept_counts, x="department", y="count",
            title="Patients by Department", color="department",
            labels={"count": "Number of Patients", "department": "Department"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        gender_counts = filtered_df["gender"].value_counts().reset_index()
        gender_counts.columns = ["gender", "count"]
        fig = px.pie(
            gender_counts, names="gender", values="count",
            title="Gender Distribution", hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.histogram(
            filtered_df, x="age", nbins=20, title="Age Distribution",
            color_discrete_sequence=["#2E86AB"],
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        monthly = filtered_df.groupby("admit_month").size().reset_index(name="admissions")
        monthly = monthly.sort_values("admit_month")
        fig = px.line(
            monthly, x="admit_month", y="admissions", markers=True,
            title="Admissions Over Time",
            labels={"admit_month": "Month", "admissions": "Admissions"},
        )
        st.plotly_chart(fig, use_container_width=True)

# --- TAB 2: Cost & Outcomes -----------------------------------------------
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        outcome_counts = filtered_df["outcome"].value_counts().reset_index()
        outcome_counts.columns = ["outcome", "count"]
        fig = px.bar(
            outcome_counts, x="outcome", y="count", color="outcome",
            title="Treatment Outcomes",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.box(
            filtered_df, x="department", y="treatment_cost", color="department",
            title="Treatment Cost by Department",
        )
        fig.update_layout(showlegend=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.scatter(
            filtered_df, x="length_of_stay", y="treatment_cost",
            color="department", size="age", hover_data=["diagnosis", "outcome"],
            title="Cost vs. Length of Stay",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        insurance_cost = filtered_df.groupby("insurance_type")["treatment_cost"].mean().reset_index()
        fig = px.bar(
            insurance_cost, x="insurance_type", y="treatment_cost",
            title="Avg. Treatment Cost by Insurance Type",
            color="insurance_type",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Diagnosis Frequency Heatmap")
    heat_data = filtered_df.pivot_table(
        index="department", columns="outcome", values="patient_id", aggfunc="count", fill_value=0
    )
    fig = go.Figure(data=go.Heatmap(
        z=heat_data.values, x=heat_data.columns, y=heat_data.index,
        colorscale="Blues"
    ))
    fig.update_layout(title="Department vs. Outcome (Patient Count)")
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 3: Sentiment Analysis --------------------------------------------
with tab3:
    st.subheader("Patient Feedback Sentiment (via TextBlob)")
    st.markdown(
        "Each piece of patient feedback is scored for **polarity** "
        "(-1 = very negative, +1 = very positive) and **subjectivity** "
        "(0 = objective/factual, 1 = subjective/opinionated) using TextBlob's "
        "built-in sentiment analyzer."
    )

    c1, c2 = st.columns(2)

    with c1:
        sentiment_counts = filtered_df["sentiment_label"].value_counts().reset_index()
        sentiment_counts.columns = ["sentiment_label", "count"]
        color_map = {"Positive": "#2ECC71", "Neutral": "#F1C40F", "Negative": "#E74C3C"}
        fig = px.pie(
            sentiment_counts, names="sentiment_label", values="count",
            title="Overall Sentiment Distribution",
            color="sentiment_label", color_discrete_map=color_map,
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.scatter(
            filtered_df, x="polarity", y="subjectivity",
            color="sentiment_label", color_discrete_map=color_map,
            hover_data=["department", "feedback"],
            title="Polarity vs. Subjectivity",
        )
        st.plotly_chart(fig, use_container_width=True)

    dept_sentiment = filtered_df.groupby("department")["polarity"].mean().reset_index()
    dept_sentiment = dept_sentiment.sort_values("polarity")
    fig = px.bar(
        dept_sentiment, x="department", y="polarity", color="polarity",
        title="Average Sentiment Polarity by Department",
        color_continuous_scale="RdYlGn",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Try It Yourself")
    user_text = st.text_area(
        "Enter sample patient feedback to analyze:",
        "The staff were kind but the wait time was too long."
    )
    if st.button("Analyze Sentiment"):
        from utils.sentiment_analysis import get_sentiment, label_sentiment
        polarity, subjectivity = get_sentiment(user_text)
        label = label_sentiment(polarity)
        st.write(f"**Sentiment:** {label}")
        st.write(f"**Polarity:** {polarity:.3f}  |  **Subjectivity:** {subjectivity:.3f}")

    st.subheader("Sample Feedback Records")
    st.dataframe(
        filtered_df[["patient_id", "department", "feedback", "polarity",
                     "subjectivity", "sentiment_label"]].reset_index(drop=True),
        use_container_width=True,
        height=300,
    )

# --- TAB 4: Raw Data -------------------------------------------------------
with tab4:
    st.subheader("Filtered Dataset")
    st.dataframe(filtered_df.reset_index(drop=True), use_container_width=True)

    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=csv,
        file_name="healthcare_data_filtered.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Built with Streamlit, Plotly, and TextBlob • Synthetic demo data")
