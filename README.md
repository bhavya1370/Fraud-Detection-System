### 💳 AI-Powered Fraud Transaction Detection System

An intelligent hybrid system that detects and explains fraudulent transactions in real-time by combining a **machine learning model** (scikit-learn) with a **local LLM** (Llama 3.2 via Ollama).  
The app provides both quantitative predictions (fraud probability) and qualitative insights (natural-language explanations) through a modern FastAPI + Streamlit interface.

--------------

### 🚀 Features

- 🧠 **Hybrid ML + LLM Approach** – Uses a PCA-based scikit-learn fraud classifier and Llama 3.2 for human-readable reasoning.  
- ⚙️ **FastAPI Backend** – Real-time inference API for fraud prediction and natural-language explanation.  
- 💬 **Streamlit UI** – Interactive dashboard for analysts to input transactions and visualize results.  
- 🔐 **Preloaded PCA Features (V1–V28)** – Automatically filled from `default_features.json` while only requiring `Time` and `Amount` inputs from users.  
- 🪶 **Explainable AI** – Combines ML fraud probabilities with LLM-generated explanations and (optional) SHAP interpretability.  

--------------

### 🧩 Architecture

User → Streamlit UI → FastAPI Backend → Fraud Model (scikit-learn)
↘→ Ollama (Llama 3.2) → Explanation


-------------


### 🛠️ Tech Stack

| Component | Tools Used |
|------------|-------------|
| **Backend** | FastAPI, Uvicorn, Python 3.11 |
| **Frontend** | Streamlit |
| **ML Model** | Scikit-learn, Joblib, PCA-transformed features |
| **LLM** | Llama 3.2 (via Ollama local runtime) |
| **Data Handling** | Pandas |
| **API Calls** | HTTPX |
| **Optional Explainability** | SHAP |


-------------


### ⚡ Setup & Installation


## 2️⃣ Create and activate a virtual environment
bash
Copy code
python -m venv venv
venv\Scripts\activate          

## 3️⃣ Install dependencies
pip install -r requirements.txt

## 4️⃣ Install and run Ollama
Download from https://ollama.ai
ollama serve
ollama pull llama3.2

## 5️⃣ Run the backend (FastAPI)
uvicorn app.app:app --reload --port 8000

## 6️⃣ Run the frontend (Streamlit)

streamlit run app/dashboard.py
Open your browser at http://localhost:8501

## 🧠 API Endpoints
Method	Endpoint	Description
POST	/predict	Returns fraud probability
POST	/explain	Returns fraud probability + LLM explanation


-------------


### 🐳 Docker Setup

## 🧩 Build the Docker Image

To containerize the project, build the image using the included Dockerfile:

docker build -t fraud-detect-ai .


# This creates a Docker image containing:

- FastAPI backend for ML predictions and LLM explanations
- Streamlit frontend for user interaction
- Preloaded dependencies (scikit-learn, pandas, FastAPI, Streamlit, Ollama client)

## 🚀 Run the Container

Start the container and expose both FastAPI (port 8000) and Streamlit (port 8501):

docker run -p 8000:8000 -p 8501:8501 fraud-detect-ai


## Then open:

🌐 FastAPI Docs → http://localhost:8000/docs

🧾 Streamlit App → http://localhost:8501


### ⚙️ Environment Variables

The app connects to Ollama (for LLM explanations) through OLLAMA_URL, You can pass this when running the container:


docker run -e OLLAMA_URL="<YOUR_OLLAMA_URL>" -p 8000:8000 -p 8501:8501 fraud-detect-ai


------------


### 🧱 Future Enhancements
Add SHAP explainability visualizations in the UI.

Implement retraining pipeline for incremental model updates.

Integrate Redis for caching predictions.


------------


### 👤 Author

Bhavya Pratap Singh
Data Analyst | AI Developer | Generative AI Enthusiast
📧 [bhavya13701@gmail.com]
🔗 LinkedIn
https://www.linkedin.com/in/bps13/
