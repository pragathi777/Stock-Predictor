import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import datetime

# 1. Page Configuration
st.set_page_config(page_title="AI Stock Analyst", layout="wide")
st.title("🤖 Advanced AI Stock Analyst & Predictor")

# Sidebar for Inputs
st.sidebar.header("User Settings")
ticker = st.sidebar.text_input("Stock Ticker", "AAPL")
train_epochs = st.sidebar.slider("Model Training Intensity (Epochs)", 1, 10, 2)

# 2. Ingestion: Fetching 10 years of data
start_date = datetime.datetime.now() - datetime.timedelta(days=365*10)
end_date = datetime.datetime.now()

@st.cache_data
def load_data(symbol):
    data = yf.download(symbol, start=start_date, end=end_date)
    # Ensure data is not empty
    if data.empty:
        return None
    return data

df = load_data(ticker)

if df is None or len(df) < 200:
    st.error("Not enough data found for this ticker. Please try a major stock like AAPL or TSLA.")
else:
    # 3. Feature Engineering
    df['MA100'] = df['Close'].rolling(100).mean()
    df['MA200'] = df['Close'].rolling(200).mean()

    # RSI Calculation
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # Tabs for Organization
    tab1, tab2, tab3 = st.tabs(["📊 Market Analysis", "🧠 AI Prediction", "💡 Recommendation"])

    with tab1:
        st.subheader(f"Price Analysis: {ticker}")
        # Interactive Candlestick Chart using Plotly
        fig_candle = go.Figure(data=[go.Candlestick(x=df.index,
                    open=df['Open'], high=df['High'],
                    low=df['Low'], close=df['Close'], name='Candlestick')])
        fig_candle.add_trace(go.Scatter(x=df.index, y=df['MA100'], name='100 Day MA', line=dict(color='orange')))
        fig_candle.add_trace(go.Scatter(x=df.index, y=df['MA200'], name='200 Day MA', line=dict(color='red')))
        st.plotly_chart(fig_candle, use_container_width=True)

    with tab2:
        st.subheader("Deep Learning Prediction (LSTM)")
        # 4. Normalization (The "Squashing" step)
        scaler = MinMaxScaler(feature_range=(0,1))
        scaled_data = scaler.fit_transform(df[['Close']].values)

        # 5. Preparing Data for the Brain
        x_train, y_train = [], []
        for i in range(100, len(scaled_data)):
            x_train.append(scaled_data[i-100:i, 0])
            y_train.append(scaled_data[i, 0])
        
        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

        # Training the Model
        with st.spinner("AI is analyzing trends..."):
            model = Sequential([
                LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)),
                LSTM(units=50),
                Dense(units=25),
                Dense(units=1)
            ])
            model.compile(optimizer='adam', loss='mean_squared_error')
            model.fit(x_train, y_train, batch_size=32, epochs=train_epochs, verbose=0)

        # Prediction Processing
        test_data = scaled_data[-(100 + 50):]
        x_test = [test_data[i-100:i, 0] for i in range(100, len(test_data))]
        x_test = np.reshape(np.array(x_test), (len(x_test), 100, 1))
        
        predictions = model.predict(x_test)
        predictions = scaler.inverse_transform(predictions) # Back to dollars

        fig_res, ax_res = plt.subplots(figsize=(10,4))
        ax_res.plot(df['Close'].tail(50).values, color='black', label="Actual Price")
        ax_res.plot(predictions, color='green', linestyle='--', label="AI Predicted Trend")
        ax_res.set_title(f"{ticker} Short-term Forecast")
        ax_res.legend()
        st.pyplot(fig_res)

    with tab3:
        st.subheader("AI Recommendation Strategy")
        
        # Fixing the Series Format Error by forcing float conversion
        try:
            current_price = float(df['Close'].iloc[-1])
            rsi_val = float(df['RSI'].iloc[-1])
            ma100_val = float(df['MA100'].iloc[-1])
            predicted_val = float(predictions[-1][0])
            
            # Metric Display
            col1, col2, col3 = st.columns(3)
            col1.metric("Current Price", f"${current_price:.2f}")
            col2.metric("RSI (14-Day)", f"{rsi_val:.2f}")
            col3.metric("100MA (Support)", f"${ma100_val:.2f}")

            st.markdown("---")
            
            # Strategy Logic
            if rsi_val < 35:
                st.success("**STRATEGY: BUY** - Stock is currently oversold.")
            elif predicted_val > current_price:
                st.info("**STRATEGY: BULLISH** - AI predicts upward momentum.")
            elif current_price < ma100_val:
                st.warning("**STRATEGY: CAUTION** - Price is trading below the 100-day average.")
            else:
                st.write("**STRATEGY: HOLD** - No strong buy/sell signals detected.")
                
        except Exception as e:
            st.error(f"Analysis Error: {e}")