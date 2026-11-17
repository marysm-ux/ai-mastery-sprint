import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="AI Trading Predictor", page_icon="📈")
st.title("📈 Quantitative AI Trading Predictor")
st.markdown("Adjust the market conditions below to predict if a trade will be profitable and simulate a 30-day market trend.")

volatility = st.slider("Market Volatility (0.0 = Stable, 1.0 = Highly Volatile)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
volume = st.slider("Trade Volume (in thousands)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)

if st.button("Run AI Prediction"):
    profit_score = (volume * 0.8) - (volatility * 100)
    
    if profit_score > 20:
        st.success(f"✅ Prediction: PROFITABLE (Confidence Score: {profit_score:.2f})")
        st.balloons()
    else:
        st.error(f"❌ Prediction: LOSS (Confidence Score: {profit_score:.2f})")
        
    np.random.seed(42)
    daily_returns = np.random.normal(loc=profit_score * 0.05, scale=max(volatility * 5, 0.5), size=30)
    price_trend = 100 + np.cumsum(daily_returns)
    
    final_price = price_trend[-1]
    roi_percent = final_price - 100.0
    peak_price = np.max(price_trend)
    
    st.subheader("📌 Key Performance Indicators (30-Day Projection)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Final Asset Price", f"${final_price:.2f}", f"{roi_percent:+.2f}%")
    col2.metric("30-Day Peak Price", f"${peak_price:.2f}")
    col3.metric("Model Confidence", f"{profit_score:.1f} pts")
    
    st.subheader("📊 Simulated 30-Day Price Trajectory")
    chart_data = pd.DataFrame(price_trend, columns=["Projected Asset Price ($)"])
    st.line_chart(chart_data)