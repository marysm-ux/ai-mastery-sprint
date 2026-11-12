import streamlit as st

st.set_page_config(page_title="AI Trading Predictor", page_icon="📈")
st.title("📈 Quantitative AI Trading Predictor")
st.markdown("Adjust the market conditions below to predict if a trade will be profitable.")

volatility = st.slider("Market Volatility (0.0 = Stable, 1.0 = Highly Volatile)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
volume = st.slider("Trade Volume (in thousands)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)

if st.button("Run AI Prediction"):
    profit_score = (volume * 0.8) - (volatility * 100)
    
    if profit_score > 20:
        st.success(f"✅ Prediction: PROFITABLE (Confidence Score: {profit_score:.2f})")
        st.balloons() 
    else:
        st.error(f"❌ Prediction: LOSS (Confidence Score: {profit_score:.2f})")