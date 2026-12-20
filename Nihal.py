import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Flat Rent AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_URL = (
  " https://gist.githubusercontent.com/Dinoxel/b97a4793ba8d76953e6115f3af95712a/raw/House_Rent_Dataset.csv"
)

FEATURES = ["BHK", "Size", "Bathroom", "City", "Furnishing Status"]
TARGET = "Rent"

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f7f5ff 0%, #eef4ff 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #302b83 0%, #6425c7 100%);
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    color: #302b83;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 0;
}
.sub-title {
    color: #64748b;
    font-size: 16px;
    margin-top: 4px;
}
.result-card {
    background: linear-gradient(115deg, #2563eb, #7c3aed, #db2777);
    padding: 28px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 10px 25px rgba(80, 50, 180, 0.20);
}
.result-card h2 {
    color: white !important;
    font-size: 22px;
    margin-bottom: 10px;
}
.result-card h1 {
    color: white !important;
    font-size: 42px;
    margin: 8px 0;
}
.info-card {
    background: white;
    border: 1px solid #e7e5f4;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 4px 14px rgba(30, 41, 59, 0.05);
}
div.stButton > button, div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #9333ea, #db2777);
    color: white;
    border: 0;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 700;
    width: 100%;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    color: white;
    border: 1px solid #ffffff;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# LOAD AND PREPARE DATA
# ---------------------------------------------------------
@st.cache_data(show_spinner="Loading the house rent dataset...")
def load_data():
    data = pd.read_csv(DATA_URL)

    # Select exactly the first 1,000 original records.
    data = data.head(1000).copy()

    # Clean column names and values.
    data.columns = data.columns.str.strip()
    required = FEATURES + [TARGET]

    missing_columns = [col for col in required if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing these required columns: "
            + ", ".join(missing_columns)
        )

    # Convert numerical columns to numeric values.
    for col in ["BHK", "Size", "Bathroom", "Rent"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Remove rows where the target rent is missing or invalid.
    data = data.dropna(subset=["Rent"])
    data = data[data["Rent"] > 0]

    # Clean categorical columns.
    for col in ["City", "Furnishing Status"]:
        data[col] = data[col].astype("string").str.strip()
        data[col] = data[col].replace("", pd.NA)
        # Convert pandas nullable strings to ordinary objects with np.nan
        # so scikit-learn's SimpleImputer can handle missing categories.
        data[col] = data[col].astype(object)
        data.loc[data[col].isna(), col] = np.nan

    # Remove impossible/non-positive property measurements.
    data = data[
        (data["BHK"].isna() | (data["BHK"] > 0)) &
        (data["Size"].isna() | (data["Size"] > 0)) &
        (data["Bathroom"].isna() | (data["Bathroom"] > 0))
    ]

    return data.reset_index(drop=True)


@st.cache_resource(show_spinner="Training the machine-learning models...")
def train_models(data):
    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    numeric_features = ["BHK", "Size", "Bathroom"]
    categorical_features = ["City", "Furnishing Status"]

    # Numeric preprocessing for Linear Regression.
    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]), numeric_features),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_features)
        ]
    )

    linear_model = Pipeline(steps=[
        ("preprocessor", linear_preprocessor),
        ("regressor", LinearRegression())
    ])

    # Polynomial features are created only from numeric columns.
    polynomial_preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_features)
        ]
    )

    polynomial_model = Pipeline(steps=[
        ("preprocessor", polynomial_preprocessor),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    linear_model.fit(X_train, y_train)
    polynomial_model.fit(X_train, y_train)

    predictions = {
        "Linear Regression": linear_model.predict(X_test),
        "Polynomial Regression": polynomial_model.predict(X_test)
    }

    metrics = {}
    for model_name, y_pred in predictions.items():
        metrics[model_name] = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2": r2_score(y_test, y_pred)
        }

    return (
        linear_model,
        polynomial_model,
        X_train,
        X_test,
        y_train,
        y_test,
        metrics
    )


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏠 Flat Rent AI")
    st.caption("Smart Property Prediction")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏡 Home", "📊 Dashboard", "🔮 Rent Prediction"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### About Project")
    st.write("Machine Learning based monthly house rent prediction system.")
    st.caption("Built with Python, Pandas and Streamlit")

# ---------------------------------------------------------
# DATA AND MODEL SETUP
# ---------------------------------------------------------
try:
    df = load_data()

    if len(df) < 20:
        st.error("Not enough valid rows to train the model. Please check the CSV.")
        st.stop()

    (
        linear_model,
        polynomial_model,
        X_train,
        X_test,
        y_train,
        y_test,
        model_metrics
    ) = train_models(df)

except Exception as error:
    st.error("The dataset could not be loaded or the model could not be trained.")
    st.exception(error)
    st.info("Check your internet connection and confirm that the CSV URL is accessible.")
    st.stop()

# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------
if page == "🏡 Home":
    st.markdown('<p class="main-title">🏠 Flat Rent AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Machine Learning powered monthly property rent estimation</p>',
        unsafe_allow_html=True
    )

    st.markdown("")
    st.markdown("### Welcome to Flat Rent AI")
    st.write(
        "Estimate the monthly rent of a property using its BHK, size, "
        "number of bathrooms, city and furnishing status."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset rows used", f"{len(df):,}")
    c2.metric("Input parameters", "5")
    c3.metric("ML algorithms", "2")

    st.markdown("### Project workflow")
    st.markdown("""
    1. Load the house rent CSV dataset.
    2. Clean missing and invalid values.
    3. Select the five input features and rent target.
    4. Split the data into training and testing sets.
    5. Train Linear Regression and Polynomial Regression.
    6. Validate models using MAE, RMSE and R².
    7. Enter property details and predict monthly rent.
    """)

    st.info("Open **Rent Prediction** from the sidebar to estimate a property's monthly rent.")

# ---------------------------------------------------------
# DASHBOARD PAGE
# ---------------------------------------------------------
elif page == "📊 Dashboard":
    st.markdown('<p class="main-title">📊 Dataset Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Explore the first 1,000 records used by this application</p>',
        unsafe_allow_html=True
    )

    a, b, c, d = st.columns(4)
    a.metric("Valid records", f"{len(df):,}")
    b.metric("Average rent", f"₹{df['Rent'].mean():,.0f}")
    c.metric("Average size", f"{df['Size'].mean():,.0f} sq.ft.")
    d.metric("Cities", f"{df['City'].nunique()}")

    st.markdown("### Model performance")
    metric_rows = []
    for name, values in model_metrics.items():
        metric_rows.append({
            "Model": name,
            "MAE (₹)": round(values["MAE"], 2),
            "RMSE (₹)": round(values["RMSE"], 2),
            "R² Score": round(values["R2"], 3)
        })
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    st.markdown("### Average rent by city")
    city_rent = (
        df.groupby("City", dropna=True)["Rent"]
        .mean()
        .sort_values(ascending=False)
    )
    st.bar_chart(city_rent)

    st.markdown("### Dataset preview")
    st.dataframe(df.head(100), use_container_width=True)

    with st.expander("View all dataset records used (up to 1,000)"):
        st.dataframe(df, use_container_width=True)

# ---------------------------------------------------------
# RENT PREDICTION PAGE
# ---------------------------------------------------------
elif page == "🔮 Rent Prediction":
    st.markdown('<p class="main-title">🔮 Flat Rent Prediction</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Enter property details to estimate monthly rent</p>',
        unsafe_allow_html=True
    )

    city_values = sorted(df["City"].dropna().unique().tolist())
    furnishing_values = sorted(
        df["Furnishing Status"].dropna().unique().tolist()
    )

    if not city_values or not furnishing_values:
        st.error("City or furnishing options are missing from the dataset.")
        st.stop()

    with st.form("rent_prediction_form"):
        st.markdown("### 🏡 Property Information")

        col1, col2 = st.columns(2)

        with col1:
            city = st.selectbox("📍 Select City", city_values)
            bhk = st.selectbox("🛏️ BHK", [1, 2, 3, 4, 5, 6])

            min_size = max(100, int(df["Size"].min()))
            max_size = max(min_size + 100, int(df["Size"].max()))
            size = st.number_input(
                "📐 Flat Size (Sq.ft.)",
                min_value=100,
                max_value=max_size,
                value=min(1000, max_size),
                step=50
            )

        with col2:
            bathroom = st.selectbox("🚿 Bathrooms", [1, 2, 3, 4, 5, 6])
            furnishing = st.selectbox(
                "🛋️ Furnishing Status",
                furnishing_values
            )
            model_choice = st.selectbox(
                "🤖 Select ML Model",
                ["Linear Regression", "Polynomial Regression"]
            )

        submitted = st.form_submit_button(
            "✨ Predict Monthly Rent",
            use_container_width=True
        )

    if submitted:
        input_data = pd.DataFrame([{
            "BHK": bhk,
            "Size": size,
            "Bathroom": bathroom,
            "City": city,
            "Furnishing Status": furnishing
        }], columns=FEATURES)

        selected_model = (
            linear_model if model_choice == "Linear Regression"
            else polynomial_model
        )

        predicted_rent = float(selected_model.predict(input_data)[0])
        predicted_rent = max(0, predicted_rent)

        st.session_state["rent_prediction"] = predicted_rent
        st.session_state["rent_inputs"] = {
            "City": city,
            "BHK": bhk,
            "Flat Size": size,
            "Bathrooms": bathroom,
            "Furnishing": furnishing,
            "Model": model_choice
        }

    if "rent_prediction" in st.session_state:
        predicted_rent = st.session_state["rent_prediction"]
        saved_inputs = st.session_state["rent_inputs"]

        st.markdown("---")
        st.markdown("### 🎉 Prediction Result")

        st.markdown(f"""
        <div class="result-card">
            <h2>ESTIMATED MONTHLY RENT</h2>
            <h1>₹{predicted_rent:,.0f}</h1>
            <p>AI Generated Rent Estimate</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🏡 Property Information")
        p1, p2, p3 = st.columns(3)
        p1.metric("City", saved_inputs["City"])
        p2.metric("BHK", saved_inputs["BHK"])
        p3.metric("Flat Size", f'{saved_inputs["Flat Size"]} sq.ft.')

        p4, p5, p6 = st.columns(3)
        p4.metric("Bathrooms", saved_inputs["Bathrooms"])
        p5.metric("Furnishing", saved_inputs["Furnishing"])
        p6.metric("Model", saved_inputs["Model"])

        st.info(
            "This prediction is an estimate based on the selected dataset "
            "and trained model. Actual rent can differ due to locality, "
            "building condition, facilities and current market conditions."
        )

        if st.button("🔄 Clear Result / Predict Again"):
            st.session_state.pop("rent_prediction", None)
            st.session_state.pop("rent_inputs", None)
            st.rerun()

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.caption(
    "Flat Rent AI | Educational Machine Learning Project | "
    "Predictions are estimates, not guaranteed market prices."
)
