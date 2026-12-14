
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Health Insight | Insurance Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0B1220 0%,
        #14243D 50%,
        #0B1220 100%
    );
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #101D35;
    border-right: 1px solid #263B5C;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: rgba(30, 50, 80, 0.85);
    border: 1px solid #344967;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #60A5FA;
    font-weight: bold;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #2563EB,
        #0EA5E9
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #1D4ED8;
    color: white;
}

hr {
    border-color: #344967;
}

/* Sidebar Dropdown */
[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #172B46 !important;
    border: 1px solid #3B5273 !important;
    border-radius: 10px !important;
}

/* Selected Dropdown Text */
[data-testid="stSidebar"] div[data-baseweb="select"] * {
    color: #FFFFFF !important;
}

/* Dropdown Menu Background */
[data-baseweb="popover"] {
    background-color: #172B46 !important;
}

[data-baseweb="menu"] {
    background-color: #172B46 !important;
}

/* Dropdown Options */
[role="option"] {
    background-color: #172B46 !important;
    color: #FFFFFF !important;
}

/* Hover Effect */
[role="option"]:hover {
    background-color: #263F60 !important;
    color: #60A5FA !important;
}

/* Selected Option */
[aria-selected="true"] {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
}


</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("insurance_model.pkl")


@st.cache_data
def load_data():
    return pd.read_excel(
        "clean_data/project_clean_data.xlsx"
    )


try:

    model = load_model()
    data = load_data()

    required_columns = [
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region",
        "charges"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:

        st.error(
            f"Missing columns: {missing_columns}"
        )

        st.stop()

except FileNotFoundError as e:

    st.error(f"File not found: {e}")
    st.stop()

except Exception as e:

    st.error(f"Loading error: {e}")
    st.stop()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "history" not in st.session_state:

    st.session_state.history = []


# ==========================================
# 5. COMMON FUNCTIONS
# ==========================================

def money(value):

    return f"${value:,.2f}"


def section_title(title, description):

    st.title(title)
    st.caption(description)
    st.divider()


# ==========================================
# 6. SIDEBAR
# ==========================================

st.sidebar.markdown(
    """
    <h1 style='color:#60A5FA;'>
    🏥 HEALTH INSIGHT
    </h1>

    <p style='color:#94A3B8;'>
    Insurance Intelligence Platform
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.menu_button(
    "MAIN MENU",
    [
        "Dashboard",
        "Prediction",
        "Prediction History",
        "Model Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "### Project Information"
)

st.sidebar.caption("Machine Learning")
st.sidebar.caption("Python | Pandas | Plotly | Streamlit")

st.sidebar.divider()

st.sidebar.metric(
    "Dataset Records",
    f"{len(data):,}"
)


# ==========================================
# 7. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    section_title(
        "📊 Insurance Analytics Dashboard",
        "Monitor customer demographics and insurance cost patterns."
    )

    # FILTERS

    st.subheader("Dataset Filters")

    f1, f2, f3 = st.columns(3)

    with f1:

        regions = sorted(
            data["region"].dropna().unique()
        )

        selected_region = st.multiselect(
            "Select Region",
            regions,
            default=regions
        )

    with f2:

        smokers = sorted(
            data["smoker"].dropna().unique()
        )

        selected_smoker = st.multiselect(
            "Smoker Status",
            smokers,
            default=smokers
        )

    with f3:

        min_age = int(data["age"].min())
        max_age = int(data["age"].max())

        age_range = st.slider(
            "Age Range",
            min_age,
            max_age,
            (min_age, max_age)
        )

    # FILTER DATA

    filtered_data = data[
        (data["region"].isin(selected_region)) &
        (data["smoker"].isin(selected_smoker)) &
        (data["age"].between(
            age_range[0],
            age_range[1]
        ))
    ]

    st.divider()

    if filtered_data.empty:

        st.warning(
            "No records match the selected filters."
        )

    else:

        # KPI CARDS

        st.subheader("Business Performance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Customers",
            f"{len(filtered_data):,}"
        )

        c2.metric(
            "Average Charges",
            money(filtered_data["charges"].mean())
        )

        c3.metric(
            "Average Age",
            f"{filtered_data['age'].mean():.1f}"
        )

        c4.metric(
            "Smokers",
            f"{(filtered_data['smoker'] == 'yes').sum():,}"
        )

        st.divider()

        # CHART 1 AND CHART 2

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Charges by Smoking Status"
            )

            fig = px.box(
                filtered_data,
                x="smoker",
                y="charges",
                color="smoker",
                template="plotly_dark",
                title="Insurance Cost Distribution"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            st.subheader(
                "Average Charges by Region"
            )

            region_data = (
                filtered_data
                .groupby("region", as_index=False)["charges"]
                .mean()
            )

            fig = px.bar(
                region_data,
                x="region",
                y="charges",
                color="region",
                template="plotly_dark",
                text_auto=".2s",
                title="Regional Cost Comparison"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # SCATTER CHART - FIXED

        st.subheader(
            "Age vs Insurance Charges"
        )

        fig = px.scatter(
            filtered_data,
            x="age",
            y="charges",
            color="smoker",
            hover_data=[
                "bmi",
                "sex",
                "region",
                "children"
            ],
            template="plotly_dark",
            title="Customer Age and Insurance Charges"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # DATA TABLE

        with st.expander(
            "View Filtered Customer Data"
        ):

            st.dataframe(
                filtered_data,
                use_container_width=True,
                hide_index=True
            )


# ==========================================
# 8. PREDICTION PAGE
# ==========================================

elif page == "Prediction":

    section_title(
        "🤖 Insurance Cost Prediction",
        "Enter customer information to estimate insurance charges."
    )

    st.info(
        "The machine learning model estimates insurance "
        "charges using customer information."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "Personal Information"
        )

        age = st.slider(
            "Customer Age",
            18,
            100,
            30
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=60.0,
            value=25.0,
            step=0.1
        )

    with col2:

        st.subheader(
            "Insurance Information"
        )

        children = st.selectbox(
            "Number of Children",
            list(range(11))
        )

        smoker = st.selectbox(
            "Smoking Status",
            ["no", "yes"]
        )

        region = st.selectbox(
            "Region",
            [
                "southwest",
                "southeast",
                "northwest",
                "northeast"
            ]
        )

    st.divider()

    if st.button(
        "🔍 Calculate Insurance Cost",
        type="primary",
        use_container_width=True
    ):

        input_data = pd.DataFrame({

            "age": [age],
            "sex": [sex],
            "bmi": [bmi],
            "children": [children],
            "smoker": [smoker],
            "region": [region]

        })

        try:

            prediction = float(
                model.predict(input_data)[0]
            )

            # STORE HISTORY

            st.session_state.history.append({

                "Date": datetime.now().strftime(
                    "%d-%m-%Y %H:%M"
                ),

                "Age": age,
                "Gender": sex,
                "BMI": bmi,
                "Children": children,
                "Smoker": smoker,
                "Region": region,

                "Predicted Charges": prediction

            })

            st.success(
                "Prediction completed successfully!"
            )

            st.subheader(
                "Prediction Result"
            )

            st.metric(
                "Estimated Insurance Cost",
                money(prediction)
            )

            # COST CATEGORY

            if prediction < 15000:

                st.success(
                    "Lower estimated cost range"
                )

            elif prediction < 30000:

                st.warning(
                    "Medium estimated cost range"
                )

            else:

                st.error(
                    "Higher estimated cost range"
                )

            # GAUGE CHART

            fig = go.Figure(

                go.Indicator(

                    mode="gauge+number",

                    value=prediction,

                    number={
                        "prefix": "$",
                        "valueformat": ",.0f"
                    },

                    title={
                        "text": "Predicted Insurance Charges"
                    },

                    gauge={

                        "axis": {
                            "range": [0, 60000]
                        },

                        "bar": {
                            "color": "#38BDF8"
                        },

                        "steps": [

                            {
                                "range": [0, 15000],
                                "color": "#14532D"
                            },

                            {
                                "range": [15000, 30000],
                                "color": "#854D0E"
                            },

                            {
                                "range": [30000, 60000],
                                "color": "#7F1D1D"
                            }

                        ]

                    }

                )

            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Cost bands are illustrative, not actual "
                "insurance classifications or quotes."
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# ==========================================
# 9. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    section_title(
        "📋 Prediction History",
        "Review and export previously generated predictions."
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Predictions",
            len(history_df)
        )

        c2.metric(
            "Average Predicted Cost",
            money(
                history_df["Predicted Charges"].mean()
            )
        )

        st.divider()

        st.subheader(
            "Customer Prediction Records"
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # PREDICTION CHART

        st.subheader(
            "Prediction Comparison"
        )

        history_chart = history_df.copy()

        history_chart["Prediction ID"] = [
            f"Customer {i+1}"
            for i in range(len(history_chart))
        ]

        fig = px.bar(
            history_chart,
            x="Prediction ID",
            y="Predicted Charges",
            color="Smoker",
            hover_data=[
                "Age",
                "BMI",
                "Region"
            ],
            template="plotly_dark",
            title="Customer Prediction Comparison"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # DOWNLOAD CSV

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction Report",
            data=csv,
            file_name="insurance_prediction_history.csv",
            mime="text/csv"
        )

        st.divider()

        if st.button(
            "🗑️ Clear Prediction History"
        ):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Make your first prediction to see the history."
        )


# ==========================================
# 10. MODEL INSIGHTS
# ==========================================

elif page == "Model Insights":

    section_title(
        "🧠 Model Insights",
        "Explore the dataset and machine learning model."
    )

    # MODEL INFORMATION

    st.subheader(
        "Model Information"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "ML Algorithm",
        type(model).__name__
    )

    c2.metric(
        "Input Features",
        6
    )

    st.caption(
        "R², MAE and RMSE should be loaded from "
        "your actual model evaluation results."
    )

    st.divider()

    # DATASET OVERVIEW

    st.subheader(
        "Dataset Overview"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Rows",
        f"{data.shape[0]:,}"
    )

    c2.metric(
        "Total Columns",
        data.shape[1]
    )

    c3.metric(
        "Missing Values",
        f"{data.isnull().sum().sum():,}"
    )

    st.divider()

    # STATISTICAL SUMMARY

    st.subheader(
        "Statistical Summary"
    )

    st.dataframe(
        data.describe(),
        use_container_width=True
    )

    # CORRELATION

    st.subheader(
        "Feature Correlation"
    )

    numeric_data = data.select_dtypes(
        include="number"
    )

    corr = numeric_data.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
        template="plotly_dark",
        title="Correlation Between Numerical Features"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # MISSING VALUE ANALYSIS

    st.subheader(
        "Data Quality Report"
    )

    missing_data = (
        data.isnull()
        .sum()
        .reset_index()
    )

    missing_data.columns = [
        "Column",
        "Missing Values"
    ]

    st.dataframe(
        missing_data,
        use_container_width=True,
        hide_index=True
    )

    # INVALID BMI REPORT

    st.subheader(
        "BMI Data Quality Check"
    )

    invalid_bmi = data[
        data["bmi"] <= 0
    ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Invalid BMI Records",
        len(invalid_bmi)
    )

    c2.metric(
        "Valid BMI Records",
        len(data) - len(invalid_bmi)
    )

    if len(invalid_bmi) > 0:

        st.warning(
            "Non-positive BMI values detected. "
            "Investigate these records before model retraining."
        )

        with st.expander(
            "View Invalid BMI Records"
        ):

            st.dataframe(
                invalid_bmi,
                use_container_width=True
            )

    else:

        st.success(
            "No non-positive BMI values found."
        )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style='text-align:center; color:#94A3B8;'>

        Health Insight | Insurance Analytics Platform

        <br>

        Built with Python, Machine Learning and Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
