
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Flat Rent AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#eef2ff,#fdf2f8,#eff6ff);
}

/* Main headings */

.main-title {
    font-size: 43px;
    font-weight: 900;
    color: #312e81;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
    margin-bottom: 30px;
}

/* Dashboard cards */

.metric-card {
    background: linear-gradient(135deg,#ffffff,#eef2ff);
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0 5px 18px rgba(49,46,129,0.10);
    border: 1px solid #dbeafe;
    text-align: center;
    margin-bottom: 15px;
}

.metric-value {
    font-size: 27px;
    font-weight: bold;
    color: #4f46e5;
}

.metric-label {
    font-size: 14px;
    color: #64748b;
}

/* Prediction banner */

.hero {
    background: linear-gradient(120deg,#4338ca,#7c3aed,#db2777);
    padding: 32px;
    border-radius: 22px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: white;
    font-size: 17px;
}

/* Prediction result */

.result-card {
    background: linear-gradient(120deg,#2563eb,#7c3aed,#db2777);
    padding: 35px;
    border-radius: 25px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 25px rgba(79,70,229,0.25);
}

.result-card h1 {
    color: white;
    font-size: 48px;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg,#2563eb,#7c3aed,#db2777);
    color: white !important;
    border: none;
    border-radius: 13px;
    padding: 13px 20px;
    font-size: 16px;
    font-weight: bold;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 18px rgba(124,58,237,0.35);
    border: none;
}

/* Input boxes */

div[data-baseweb="select"] > div {
    border-radius: 10px;
}

.stNumberInput input {
    border-radius: 10px;
}

/* Section headings */

h2 {
    color: #4338ca;
}

h3 {
    color: #6d28d9;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#312e81,#6d28d9);
}

section[data-testid="stSidebar"] * {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None


# =====================================================
# DATASET
# =====================================================

URL = "https://raw.githubusercontent.com/mohamedsalama-eng/Indian-House-Rent/main/Indian_House_Rent_Dataset.csv"


@st.cache_data
def load_data():

    df = pd.read_csv(URL)

    df.columns = df.columns.str.strip()

    for col in ["Size", "Rent"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df["BHK"] = pd.to_numeric(
        df["BHK"].astype(str).str.extract(
            r"(\d+\.?\d*)"
        )[0],
        errors="coerce"
    )

    df["Bathroom"] = pd.to_numeric(
        df["Bathroom"].astype(str).str.extract(
            r"(\d+\.?\d*)"
        )[0],
        errors="coerce"
    )

    cities = [
        "Kolkata", "Mumbai", "Bangalore",
        "Delhi", "Chennai", "Hyderabad"
    ]

    def clean_city(value):

        value = str(value).lower()

        for city in cities:

            if city.lower() in value:
                return city

        return np.nan

    df["City"] = df["City"].apply(clean_city)

    def clean_furnishing(value):

        value = str(value).lower()

        if "semi" in value:
            return "Semi-Furnished"

        elif "unfurnished" in value:
            return "Unfurnished"

        elif "furnished" in value:
            return "Furnished"

        return np.nan

    df["Furnishing Status"] = (
        df["Furnishing Status"].apply(clean_furnishing)
    )

    df = df.dropna(
        subset=[
            "City",
            "BHK",
            "Size",
            "Bathroom",
            "Furnishing Status",
            "Rent"
        ]
    )

    df = df[
        (df["Rent"] > 0) &
        (df["Size"] > 0) &
        (df["BHK"] > 0) &
        (df["Bathroom"] > 0)
    ]

    return df.reset_index(drop=True)


try:

    original_df = load_data()

except Exception:

    st.error(
        "Unable to load dataset. Check your internet connection."
    )

    st.stop()


if len(original_df) < 10:

    st.error("Dataset contains insufficient records.")

    st.stop()


# =====================================================
# GENERATE 1000 ROWS
# =====================================================

def generate_data(data, target=1000):

    original_count = len(data)

    data = data.copy()

    if original_count >= target:

        return data, original_count, 0

    extra = target - original_count

    rng = np.random.default_rng(42)

    synthetic = data.sample(
        n=extra,
        replace=True,
        random_state=42
    ).copy()

    synthetic["Size"] = (
        synthetic["Size"] *
        rng.normal(1, 0.04, extra)
    ).clip(lower=100).round()

    synthetic["Rent"] = (
        synthetic["Rent"] *
        rng.normal(1, 0.05, extra)
    ).clip(lower=1).round()

    final_data = pd.concat(
        [data, synthetic],
        ignore_index=True
    )

    return final_data, original_count, extra


df, original_rows, generated_rows = generate_data(
    original_df,
    1000
)


# =====================================================
# MACHINE LEARNING DATA
# =====================================================

numeric_features = [
    "BHK",
    "Size",
    "Bathroom"
]

categorical_features = [
    "City",
    "Furnishing Status"
]

features = [
    "City",
    "BHK",
    "Size",
    "Bathroom",
    "Furnishing Status"
]

X = df[features]
y = df["Rent"]


# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# =====================================================
# LINEAR REGRESSION
# =====================================================

linear_preprocessor = ColumnTransformer(
    transformers=[

        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        ),

        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )

    ]
)


linear_model = Pipeline(
    steps=[

        ("preprocessor", linear_preprocessor),

        ("model", LinearRegression())

    ]
)


linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)


# =====================================================
# POLYNOMIAL REGRESSION
# =====================================================

poly_numeric = Pipeline(
    steps=[

        ("imputer", SimpleImputer(strategy="median")),

        (
            "polynomial",
            PolynomialFeatures(
                degree=2,
                include_bias=False
            )
        )

    ]
)


poly_preprocessor = ColumnTransformer(
    transformers=[

        (
            "numeric",
            poly_numeric,
            numeric_features
        ),

        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )

    ]
)


poly_model = Pipeline(
    steps=[

        ("preprocessor", poly_preprocessor),

        ("model", LinearRegression())

    ]
)


poly_model.fit(X_train, y_train)

poly_predictions = poly_model.predict(X_test)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🏠 Flat Rent AI")

    st.write("Smart Property Prediction")

    st.divider()

    if st.button("🏡 Home", use_container_width=True):

        st.session_state.page = "home"
        st.rerun()

    if st.button("📊 Dashboard", use_container_width=True):

        st.session_state.page = "dashboard"
        st.rerun()

    if st.button("🔍 Rent Prediction", use_container_width=True):

        st.session_state.page = "home"
        st.rerun()

    st.divider()

    st.write("### About Project")

    st.write(
        "Machine Learning based house rent prediction system."
    )

    st.caption("Built with Python and Streamlit")


# =====================================================
# RESULT PAGE
# =====================================================

if st.session_state.page == "result":

    st.markdown(
        '<div class="main-title">🎉 Prediction Result</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Your estimated monthly flat rent</div>',
        unsafe_allow_html=True
    )

    result = st.session_state.prediction_data

    if result is not None:

        st.markdown(
            f"""
            <div class="result-card">

                <h2 style="color:white;">
                    ESTIMATED MONTHLY RENT
                </h2>

                <h1>₹{result['rent']:,.0f}</h1>

                <p>AI Generated Rent Estimate</p>

            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.header("🏡 Property Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("City", result["city"])
        c2.metric("BHK", result["bhk"])
        c3.metric("Flat Size", f"{result['size']} Sq.ft")

        c1, c2, c3 = st.columns(3)

        c1.metric("Bathrooms", result["bathroom"])
        c2.metric("Furnishing", result["furnishing"])
        c3.metric("Model", result["model"])

        st.info(
            "This prediction is an estimate based on the dataset. "
            "Actual rent can differ depending on location, facilities "
            "and market conditions."
        )

    col1, col2 = st.columns(2)

    with col1:

        if st.button("🏠 Back to Home", use_container_width=True):

            st.session_state.page = "home"
            st.rerun()

    with col2:

        if st.button("🔄 Predict Again", use_container_width=True):

            st.session_state.page = "home"
            st.rerun()

    st.stop()


# =====================================================
# HOME PAGE
# =====================================================

if st.session_state.page == "home":

    st.markdown(
        '<div class="main-title">🏠 Flat Rent Estimator</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI Powered House Rent Prediction System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="hero">

            <h1>Find Your Perfect Flat Rent</h1>

            <p>
                Smart Machine Learning Predictions
                Across Indian Cities
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    # Dataset metrics

    st.header("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Flats", f"{len(df):,}")

    c2.metric("Average Rent", f"₹{df['Rent'].mean():,.0f}")

    c3.metric("Average Size", f"{df['Size'].mean():,.0f} Sq.ft")

    c4.metric("Cities", df["City"].nunique())

    st.divider()

    st.header("🏡 Enter Your Flat Details")

    st.write(
        "Fill in the details below to calculate estimated monthly rent."
    )

    col1, col2 = st.columns(2)

    with col1:

        city = st.selectbox(
            "🌆 Select City",
            sorted(df["City"].unique())
        )

        bhk = st.number_input(
            "🛏️ Number of BHK",
            min_value=1,
            max_value=10,
            value=2
        )

        size = st.number_input(
            "📐 Flat Size (Sq.ft)",
            min_value=100,
            max_value=10000,
            value=1000
        )

    with col2:

        bathroom = st.number_input(
            "🚿 Number of Bathrooms",
            min_value=1,
            max_value=10,
            value=2
        )

        furnishing = st.selectbox(
            "🛋️ Furnishing Status",
            [
                "Unfurnished",
                "Semi-Furnished",
                "Furnished"
            ]
        )

        model_choice = st.selectbox(
            "🤖 Select ML Model",
            [
                "Linear Regression",
                "Polynomial Regression"
            ]
        )

    st.write("")

    if st.button(
        "🚀 PREDICT MY FLAT RENT",
        type="primary",
        use_container_width=True
    ):

        user_data = pd.DataFrame([{

            "City": city,

            "BHK": bhk,

            "Size": size,

            "Bathroom": bathroom,

            "Furnishing Status": furnishing

        }])

        if model_choice == "Linear Regression":

            prediction = linear_model.predict(user_data)[0]

        else:

            prediction = poly_model.predict(user_data)[0]

        st.session_state.prediction_data = {

            "rent": max(0, prediction),

            "city": city,

            "bhk": bhk,

            "size": size,

            "bathroom": bathroom,

            "furnishing": furnishing,

            "model": model_choice

        }

        st.session_state.page = "result"

        st.rerun()

    st.divider()

    # Model performance

    st.header("📈 Machine Learning Performance")

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Linear Regression")

        st.metric(
            "MAE",
            f"₹{mean_absolute_error(y_test, linear_predictions):,.0f}"
        )

        st.metric(
            "RMSE",
            f"₹{np.sqrt(mean_squared_error(y_test, linear_predictions)):,.0f}"
        )

        st.metric(
            "R2 Score",
            f"{r2_score(y_test, linear_predictions):.3f}"
        )

    with c2:

        st.subheader("Polynomial Regression")

        st.metric(
            "MAE",
            f"₹{mean_absolute_error(y_test, poly_predictions):,.0f}"
        )

        st.metric(
            "RMSE",
            f"₹{np.sqrt(mean_squared_error(y_test, poly_predictions)):,.0f}"
        )

        st.metric(
            "R2 Score",
            f"{r2_score(y_test, poly_predictions):.3f}"
        )


# =====================================================
# DASHBOARD PAGE
# =====================================================

if st.session_state.page == "dashboard":

    st.markdown(
        '<div class="main-title">📊 Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore Indian flat rent data</div>',
        unsafe_allow_html=True
    )

    st.header("📁 Dataset Records")

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Records", original_rows)

    c2.metric("Generated Records", generated_rows)

    c3.metric("Total Records", len(df))

    # Rent distribution

    st.subheader("📊 Rent Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="Rent",
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Monthly Rent (₹)")
    ax.set_ylabel("Number of Flats")
    ax.grid(axis="y", alpha=0.3)

    st.pyplot(fig)

    plt.close(fig)

    # Flat size and rent

    st.subheader("📐 Flat Size vs Rent")

    fig2, ax2 = plt.subplots(figsize=(10, 5))

    ax2.scatter(
        df["Size"],
        df["Rent"],
        alpha=0.5
    )

    ax2.set_xlabel("Flat Size (Sq.ft)")
    ax2.set_ylabel("Monthly Rent (₹)")
    ax2.grid(True)

    st.pyplot(fig2)

    plt.close(fig2)

    # Actual vs predicted

    st.subheader("📈 Actual vs Predicted Rent")

    fig3, ax3 = plt.subplots(figsize=(10, 5))

    ax3.scatter(
        y_test,
        linear_predictions,
        alpha=0.5,
        label="Linear"
    )

    ax3.scatter(
        y_test,
        poly_predictions,
        alpha=0.5,
        label="Polynomial"
    )

    ax3.set_xlabel("Actual Rent")
    ax3.set_ylabel("Predicted Rent")
    ax3.legend()
    ax3.grid(True)

    st.pyplot(fig3)

    plt.close(fig3)

    # Dataset table

    st.header("📋 Dataset Preview")

    st.dataframe(
        df.head(50),
        use_container_width=True
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#64748b;">

        <b>🏠 Flat Rent Estimator</b>

        <p>
        Developed using Python | Pandas | NumPy |
        Matplotlib | Seaborn | Scikit-learn | Streamlit
        </p>

        <p>AI & Machine Learning Project</p>

    </div>
    """,
    unsafe_allow_html=True
)
 
