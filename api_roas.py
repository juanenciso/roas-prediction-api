from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI
from pydantic import BaseModel

# ============ CONFIG ============
CHECKPOINT_PATH = Path("roas_regressor_simple_mlflow.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============ MODELO ============
class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

input_dim = ckpt["input_dim"]
feature_names: List[str] = ckpt["feature_names"]
num_cols: List[str] = ckpt["num_cols"]
cat_dummy_cols: List[str] = ckpt["cat_dummy_cols"]

# Precompute índice de cada feature para no usar .index() cada vez
feature_index = {name: i for i, name in enumerate(feature_names)}

model = MLP(input_dim).to(DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

print("Modelo cargado. input_dim =", input_dim)
print("Primeras features:", feature_names[:10], "...")


# ============ FASTAPI SCHEMAS ============
class RoasRequest(BaseModel):
    cost: float
    revenue: float
    impressions: int
    clicks: int
    purchases: int
    campaign_id: str
    source_id: str


class RoasResponse(BaseModel):
    predicted_roas: float


class RoasBatchRequest(BaseModel):
    items: List[RoasRequest]


class RoasBatchResponse(BaseModel):
    predicted_roas: List[float]


# ============ APP ============
app = FastAPI(
    title="ROAS Prediction API",
    description="API para predecir ROAS 7d por campaña/fuente basada en un modelo PyTorch.",
    version="0.2.0",
)


def build_feature_vector(req: RoasRequest) -> np.ndarray:
    """
    Construye el vector de features en el mismo orden que feature_names.
    """
    vec = np.zeros(len(feature_names), dtype=np.float32)

    # Numéricas
    num_map = {
        "cost": req.cost,
        "revenue": req.revenue,
        "impressions": req.impressions,
        "clicks": req.clicks,
        "purchases": req.purchases,
    }

    for name, val in num_map.items():
        idx = feature_index.get(name)
        if idx is not None:
            vec[idx] = float(val)

    # Categóricas: one-hot
    camp_dummy = f"campaign_id_{req.campaign_id}"
    src_dummy = f"source_id_{req.source_id}"

    for col in [camp_dummy, src_dummy]:
        idx = feature_index.get(col)
        if idx is not None:
            vec[idx] = 1.0

    return vec


# ============ ENDPOINTS ============
@app.get("/")
def read_root():
    return {"message": "ROAS API up. Use /docs for Swagger UI."}


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "input_dim": input_dim}


@app.get("/model_info")
def model_info():
    return {
        "input_dim": input_dim,
        "num_features": len(num_cols),
        "cat_features": len(cat_dummy_cols),
        "num_cols": num_cols,
        "cat_dummy_cols_example": cat_dummy_cols[:5],
    }


@app.post("/predict", response_model=RoasResponse)
def predict_roas(req: RoasRequest):
    vec = build_feature_vector(req)
    x = torch.from_numpy(vec).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(x).item()
    return RoasResponse(predicted_roas=pred)


@app.post("/predict_many", response_model=RoasBatchResponse)
def predict_roas_batch(req_batch: RoasBatchRequest):
    if len(req_batch.items) == 0:
        return RoasBatchResponse(predicted_roas=[])

    mat = np.stack([build_feature_vector(r) for r in req_batch.items], axis=0)
    x = torch.from_numpy(mat).to(DEVICE)
    with torch.no_grad():
        preds = model(x).cpu().numpy().tolist()

    return RoasBatchResponse(predicted_roas=preds)

