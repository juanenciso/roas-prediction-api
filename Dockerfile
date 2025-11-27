FROM python:3.9-slim

# Evitar buffering en logs
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copiar dependencias
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copiar código y modelo
COPY api_roas.py .
COPY roas_regressor_simple_mlflow.pt .

# Exponer puerto
EXPOSE 8000

# Comando por defecto
CMD ["uvicorn", "api_roas:app", "--host", "0.0.0.0", "--port", "8000"]

