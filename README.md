# 📈 ROAS Prediction API (FastAPI + PyTorch + MLflow + Docker)

A complete end-to-end machine learning system to predict Return On Ad Spend (ROAS) using synthetic marketing data inspired by a large city campaign (e.g., McDonald's Grimace promotion).  
Includes: data generation → model training → MLflow tracking → real-time API → Docker deployment.

> ⚠ All datasets are synthetic. No real advertising data is used.

---

## 🗂 Project Structure

Proyecto_1/
├── api_roas.py
├── data/ / data_light/
├── generate_marketing_data*.py
├── train_roas_model.py
├── train_roas_model_mlflow.py
├── roas_regressor_simple*.pt
├── mlruns/
├── requirements.txt
└── Dockerfile


---

## ⚙️ 1. Setup

```bash
cd ~/Desktop/Proyecto_1
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install mlflow
```
```
Dependencies (requirements.txt):
```
```
fastapi
uvicorn[standard]
torch
numpy
pandas
```
---

## 🧪 2. Generate Synthetic Data

```
python generate_marketing_data_light.py
```
---


## 🤖 3. Train the Model

A) Simple training
```
python train_roas_model.py
roas_regressor_simple.pt
```
```
B) Training with MLflow

python train_roas_model_mlflow.py
mlflow ui --port 5000

roas_regressor_simple_mlflow.pt
mlruns/
```
---

## 🌐 4. Serve the Model (FastAPI)

Start API locally:
```
uvicorn api_roas:app --reload
Swagger UI:
👉 http://127.0.0.1:8000/docs
```
Example prediction
```
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "cost": 100.0,
    "revenue": 250.0,
    "impressions": 10000,
    "clicks": 200,
    "purchases": 20,
    "campaign_id": "C1_Grimace_AT",
    "source_id": "facebook"
  }'

curl -X POST "http://127.0.0.1:8000/predict_many" \
  -H "Content-Type: application/json" \
  -d '{ "items": [ ... ] }'
```

---

## 🐳 5. Docker Deployment
Build:
```
docker build -t roas-api .
Run:

docker run -p 8000:8000 roas-api

API available at:
http://127.0.0.1:8000
http://127.0.0.1:8000/docs
```
---

## 🙋‍♂️ Author
Juan Sebastián Enciso
Data Scientist & Bioinformatician
Production ML • MLOps • Real-Time Analytics




