import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Crypto Fear and Greed Prediction",
    page_icon="📊",
    layout="wide"
)


# TITLE

st.title("📊 Crypto Fear and Greed Index Prediction")

st.write(
    "An interactive machine learning application "
    "for analyzing and predicting cryptocurrency market sentiment."
)


# LOAD DATA

@st.cache_data
def load_data():

    df = pd.read_excel("fear_and_greed_index.csv.xlsx")

    df.columns = [
        'date',
        'fng_value',
        'fng_classification'
    ]

    df['date'] = pd.to_datetime(df['date'])

    df['fng_value'] = pd.to_numeric(
        df['fng_value'],
        errors='coerce'
    )

    df = df.drop_duplicates()

    df = df.sort_values(
        by='date'
    ).reset_index(drop=True)

    return df


df = load_data()


# SIDEBAR

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Data Analysis",
        "Model Prediction"
    ]
)


# FEATURE ENGINEERING

data = df.copy()

data['lag_1'] = data['fng_value'].shift(1)
data['lag_2'] = data['fng_value'].shift(2)
data['lag_3'] = data['fng_value'].shift(3)
data['lag_7'] = data['fng_value'].shift(7)
data['lag_14'] = data['fng_value'].shift(14)
data['lag_30'] = data['fng_value'].shift(30)

data['rolling_mean_7'] = (
    data['fng_value'].shift(1).rolling(7).mean()
)

data['rolling_mean_14'] = (
    data['fng_value'].shift(1).rolling(14).mean()
)

data['rolling_std_7'] = (
    data['fng_value'].shift(1).rolling(7).std()
)

data['day_of_week'] = data['date'].dt.dayofweek
data['month'] = data['date'].dt.month

data['target'] = data['fng_value'].shift(-1)

data = data.dropna().reset_index(drop=True)


features = [
    'lag_1',
    'lag_2',
    'lag_3',
    'lag_7',
    'lag_14',
    'lag_30',
    'rolling_mean_7',
    'rolling_mean_14',
    'rolling_std_7',
    'day_of_week',
    'month'
]


X = data[features]
y = data['target']


# TRAIN TEST SPLIT

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


# TRAIN MODELS

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

}


trained_models = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    trained_models[name] = model


# DASHBOARD PAGE

if page == "Dashboard":

    st.header("Market Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Fear & Greed Score",
        round(df['fng_value'].mean(), 2)
    )

    col3.metric(
        "Latest Index Value",
        round(df['fng_value'].iloc[-1], 2)
    )

    st.subheader("Historical Fear and Greed Index")

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        df['date'],
        df['fng_value']
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Fear and Greed Score")

    st.pyplot(fig)

    st.subheader("Market Sentiment Distribution")

    sentiment = df['fng_classification'].value_counts()

    fig, ax = plt.subplots()

    sentiment.plot(
        kind='bar',
        ax=ax
    )

    st.pyplot(fig)


# DATA ANALYSIS PAGE

elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20))

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    st.subheader("Sentiment Distribution")

    fig, ax = plt.subplots()

    df['fng_classification'].value_counts().plot(
        kind='bar',
        ax=ax
    )

    st.pyplot(fig)


# MODEL PREDICTION PAGE

elif page == "Model Prediction":

    st.header("Machine Learning Predictions")

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        list(trained_models.keys())
    )

    model = trained_models[selected_model]

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", round(mae, 3))

    col2.metric("RMSE", round(rmse, 3))

    col3.metric("R² Score", round(r2, 3))

    st.subheader("Actual vs Predicted Values")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        y_test.values,
        label="Actual Values"
    )

    ax.plot(
        predictions,
        label="Predicted Values"
    )

    ax.legend()

    st.pyplot(fig)


    # NEXT DAY PREDICTION

    st.subheader("Predict Next-Day Fear and Greed Score")

    latest_features = X.iloc[[-1]]

    next_prediction = model.predict(
        latest_features
    )[0]

    next_prediction = np.clip(
        next_prediction,
        0,
        100
    )

    st.metric(
        "Predicted Next-Day Index",
        f"{next_prediction:.2f}"
    )

    if next_prediction <= 24:

        sentiment = "Extreme Fear"

    elif next_prediction <= 44:

        sentiment = "Fear"

    elif next_prediction <= 55:

        sentiment = "Neutral"

    elif next_prediction <= 75:

        sentiment = "Greed"

    else:

        sentiment = "Extreme Greed"

    st.success(
        f"Predicted Market Sentiment: {sentiment}"
    )

    st.info(
        "This prediction is based on historical "
        "Fear and Greed Index data and is not "
        "a guarantee of future market conditions."
    )