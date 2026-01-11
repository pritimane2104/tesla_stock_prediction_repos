import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="centered"
)

# ---------------- CSS STYLING ----------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}

h1, h2, h3 {
    color: #2c3e50;
}

.pred-box {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
    box-shadow: 0 4px 8px rgba(0,0,0,0.08);
    color: black;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL & SCALER ----------------
model = load_model("tuned_lstm_model.keras")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

WINDOW_SIZE = 60

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center;'>📈 Stock Price Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>AI-powered future stock price forecasting using LSTM</p>", unsafe_allow_html=True)
st.markdown("---")

# ---------------- USER INPUT ----------------
days = st.selectbox(
    "Select number of days to predict",
    [1, 5, 10]
)

# Sample data button
if st.button("Use Sample Input"):
    st.session_state.sample_prices = ",".join(str(700 + i) for i in range(60))

last_60_prices = st.text_area(
    "Enter last 60 closing prices (comma separated)",
    value=st.session_state.get("sample_prices", ""),
    height=120
)

# ---------------- PREDICTION ----------------
if st.button("Predict"):
    try:
        # Clean & parse input safely
        prices = [
            float(x.strip())
            for x in last_60_prices.replace("\n", "").split(",")
            if x.strip() != ""
        ]
        prices = np.array(prices)

        if len(prices) != 60:
            st.error(f"Please enter exactly 60 values. You entered {len(prices)}.")
            st.stop()

        # Scale input
        prices_scaled = scaler.transform(prices.reshape(-1, 1))
        current_sequence = prices_scaled.reshape(-1)

        predictions = []

        for _ in range(days):
            pred = model.predict(
                current_sequence.reshape(1, WINDOW_SIZE, 1),
                verbose=0
            )
            predictions.append(pred[0, 0])
            current_sequence = np.append(current_sequence[1:], pred)

        # Inverse transform predictions
        predictions = scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        )

        # ---------------- OUTPUT ----------------
        st.success("Prediction Successful!")

        st.subheader("📊 Predicted Prices")

        for i, price in enumerate(predictions, 1):
            st.markdown(
                f"""
                <div class="pred-box">
                    <b>Day {i}</b><br>
                    💰 Predicted Price: <b>₹{price[0]:.2f}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

        # ---------------- GRAPH ----------------
        plt.figure(figsize=(8, 4))
        plt.plot(predictions, marker="o", linewidth=2, color="#27ae60")
        plt.fill_between(range(len(predictions)), predictions.flatten(), alpha=0.15)
        plt.title("Future Stock Price Trend")
        plt.xlabel("Days Ahead")
        plt.ylabel("Predicted Price")
        plt.grid(True)
        st.pyplot(plt)

    except Exception as e:
        st.error(f"Error: {e}")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; font-size:12px;'>Built using LSTM & Streamlit</p>",
    unsafe_allow_html=True
)
