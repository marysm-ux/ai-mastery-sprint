# AI Engineering & Algorithmic Sprint

## Live Cloud Demo
🚀 **Interact with the deployed AI model live in your browser:**  
https://marysm-ux-ai-mastery-sprint-day7-ui-x2sg6t.streamlit.app/

## Business Impact
This repository contains a high-performance Machine Learning pipeline, REST API, and interactive cloud web application designed to predict algorithmic trading profitability based on market volatility and trade volume.

## Technical Architecture
* **Quantitative Risk Modeling:** Vectorized Geometric Brownian Motion (GBM) Monte Carlo engine calibrated from live global & NSE market feeds (`yfinance` with TTL caching), computing Sharpe Ratio, 95% Value at Risk (VaR), and Maximum Drawdown (MDD)
* **Data Processing:** NumPy (C-optimized vectorization and broadcasting) and Pandas
* **Classical ML & Deep Learning:** Scikit-Learn (Logistic Regression) and PyTorch (Neural Networks & Backpropagation)
* **API & Cloud Deployment:** FastAPI, Uvicorn (ASGI web serving), and automated CI/CD on Streamlit Community Cloud
* **Algorithmic Efficiency:** $O(n)$ Sliding Window, $O(n)$ Two-Pointers, $O(\log n)$ Binary Search, $O(1)$ Hash Sets & Hash Maps, $O(n)$ Stacks, $O(1)$ Deques, $O(\log n)$ Two-Heap Priority Queues (Streaming Median), and $O(n)$ Monotonic Deques (Sliding Window Maximum).

## Local Setup
1. Clone the repository: `git clone https://github.com/marym-ux/ai-mastery-sprint.git`
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment and install dependencies: `pip install -r requirements.txt`
4. Run the API server: `uvicorn day6_api:app --reload`
5. Launch the local Web UI: `streamlit run day7_ui.py`