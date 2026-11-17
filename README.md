# AI Engineering & Algorithmic Sprint

## Live Cloud Demo
🚀 **Interact with the deployed AI model live in your browser:**  
https://marysm-ux-ai-mastery-sprint-day7-ui-x2sg6t.streamlit.app/

## Business Impact
This repository contains a high-performance Machine Learning pipeline, REST API, and interactive cloud web application designed to predict algorithmic trading profitability based on market volatility and trade volume.

## Technical Architecture
* **Data Processing:** NumPy (C-optimized vectorization and broadcasting)
* **Classical ML:** Scikit-Learn (Logistic Regression for feature weight analysis)
* **Deep Learning:** PyTorch (Neural Networks and Backpropagation)
* **API & Cloud Deployment:** FastAPI, Uvicorn (ASGI web serving), and Streamlit Community Cloud
* **Algorithmic Efficiency:** Implementation of $O(n)$ Sliding Window, $O(n)$ Two-Pointers, $O(\log n)$ Binary Search, $O(1)$ Hash Sets & Hash Maps, $O(n)$ Stacks, and $O(1)$ Queues.

## Local Setup
1. Clone the repository: `git clone https://github.com/marym-ux/ai-mastery-sprint.git`
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment and install dependencies: `pip install -r requirements.txt`
4. Run the API server: `uvicorn day6_api:app --reload`
5. Launch the local Web UI: `streamlit run day7_ui.py`