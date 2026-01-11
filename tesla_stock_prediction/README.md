Stock Price Prediction using LSTM

This project predicts future stock prices using a deep learning approach based on LSTM (Long Short-Term Memory) networks. It includes data preprocessing, model training, evaluation, multi-day forecasting, and a Streamlit-based web application.

Features

Time-series stock price prediction

LSTM and SimpleRNN models

Model evaluation using RMSE

1-day, 5-day, and 10-day price forecasting

Hyperparameter tuning using Keras Tuner

Interactive Streamlit web app

Technologies Used

Python

TensorFlow / Keras

NumPy, Pandas, Matplotlib

Scikit-learn

Streamlit

How to Run the App

Install dependencies:

pip install -r requirements.txt

Run Streamlit app:

streamlit run app.py

Project Files

app.py – Streamlit application

tuned_lstm_model.keras – Trained LSTM model

scaler.pkl – Scaler for data normalization

requirements.txt – Required libraries

Conclusion

This project demonstrates how deep learning models like LSTM can be effectively used for stock price prediction and deployed using a simple web interface.