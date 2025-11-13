# ===========================
# 1️⃣ Base Image
# ===========================
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Set working directory
WORKDIR /app

# ===========================
# 2️⃣ Install dependencies
# ===========================
COPY requirements.txt .

RUN pip install --no-cache-dir torch==2.5.1+cpu torchvision==0.20.1+cpu torchaudio==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# ===========================
# 3️⃣ Copy project files
# ===========================
COPY . .

# ===========================
# 4️⃣ Expose necessary ports
# ===========================
# 8000 -> FastAPI backend
# 8501 -> Streamlit frontend
EXPOSE 8000 8501

# ===========================
# 5️⃣ Start both FastAPI + Streamlit
# ===========================

CMD ["bash", "-c", "uvicorn app.app:app --host 0.0.0.0 --port 8000 & streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0"]

