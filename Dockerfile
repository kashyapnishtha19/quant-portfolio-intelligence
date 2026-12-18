FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir numpy pandas scipy matplotlib openpyxl streamlit plotly fastapi uvicorn

COPY . .

# Pre-build warehouse, Excel model, PDF tearsheet & HTML terminal inside image
RUN python run_pipeline.py

EXPOSE 8501 8000

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
