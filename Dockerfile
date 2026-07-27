FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn joblib scikit-learn numpy scipy
COPY src/ src/
COPY serve/ serve/
COPY artifacts/ artifacts/
EXPOSE 8000
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
