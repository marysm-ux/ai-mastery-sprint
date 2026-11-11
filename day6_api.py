from fastapi import FastAPI
import random

# Initialize the API application
app = FastAPI(title="Stock Prediction API", description="AI API for trade profitability")

# This is a "route". When someone visits this URL, this function runs.
@app.get("/")
def home():
    return {"message": "Welcome to the AI Trading API. Go to /predict to use the model."}

# This endpoint accepts Volatility and Volume, and returns an AI prediction
@app.get("/predict")
def predict_trade(volatility: float, volume: float):
    # For today, we simulate the ML model's logic we learned on Day 4. 
    # High volume + low volatility = Profitable.
    
    # Calculate a synthetic probability score based on the inputs
    profit_score = (volume * 0.8) - (volatility * 100)
    
    is_profitable = bool(profit_score > 20)
    confidence = round(random.uniform(75.0, 95.0), 2) # Simulated confidence metric
    
    return {
        "input_volatility": volatility,
        "input_volume": volume,
        "prediction": "PROFITABLE" if is_profitable else "LOSS",
        "model_confidence_percent": confidence
    }