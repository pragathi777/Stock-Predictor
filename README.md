#  Stock Trend Predictor & Analyst

A professional-grade stock market dashboard that uses **Long Short-Term Memory (LSTM)** neural networks to predict price trends and provides automated financial recommendations based on technical indicators.

---

##  The Project "Pipeline"
This project follows a strict data science workflow to ensure accuracy and performance:

1. **Ingestion**: Real-time scraping of 10-year historical stock data via the `yfinance` API.
2. **Normalization**: Scaling raw stock prices (ranging from $10 to $2000+) into a (0, 1) range using `MinMaxScaler` to stabilize neural network training.
3. **The Brain (LSTM)**: A Deep Learning model designed for time-series data. It analyzes the patterns of the last 100 days to predict the trend of the 101st day.
4. **Visualization**: Interactive Candlestick charts (Plotly) and static forecast plots (Matplotlib) integrated into a Streamlit web interface.

---

##  Tech Stack
| Category | Technology | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.12 | Core programming environment |
| **Deep Learning** | TensorFlow / Keras | Building and training the LSTM model |
| **Data Handling** | Pandas & NumPy | Data manipulation and array processing |
| **Scraping** | yfinance | Fetching market data from Yahoo Finance |
| **Frontend** | Streamlit | Web application framework and UI |
| **Charts** | Plotly & Matplotlib | Interactive and static data visualization |

---

##  Installation & Setup

### Prerequisites
* Python 3.12.x
* VS Code (or any IDE)

### 1. Clone the repository
bash
git clone [https://github.com/your-username/stock-predictor-ai.git](https://github.com/your-username/stock-predictor-ai.git)
cd stock-predictor-ai

### 2. Install Dependencies
Bash
py -3.12 -m pip install streamlit yfinance pandas numpy matplotlib scikit-learn tensorflow plotly

### 3. Run the Application
Bash
py -3.12 -m streamlit run app.py


## Features


Interactive Market Analysis: Zoomable candlestick charts with 100-day and 200-day Moving Averages.

AI Forecast: Visual comparison between actual price trends and the AI's predicted direction.

Smart Recommendations: Automated logic that checks RSI levels and AI predictions to suggest Buy, Sell, or Hold strategies.

Customizable Training: Sidebar slider to adjust the number of training epochs for the model.

## Disclaimer


This tool is for educational purposes only. The AI predictions are based on historical mathematical patterns and should not be used as professional financial advice. Always perform your own due diligence before investing.
