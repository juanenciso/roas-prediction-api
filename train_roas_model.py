import pandas as pd
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ======================
# CONFIG
# ======================
DATA_PATH = Path("data_light/roas_7d_light.csv")
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    print("Usando dispositivo:", DEVICE)

    # 1) Cargar datos
    df = pd.read_csv(DATA_PATH)
    print("Dtypes originales:\n", df.dtypes)

    # Columnas numéricas que vamos a usar
    num_cols = ["cost", "revenue", "impressions", "clicks", "purchases"]

    # Asegurar que todas las columnas numéricas y el target son floats
    for c in num_cols + ["roas_7d"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Quitar filas con NaN en numéricas o en el target, y coste > 0
    df = df.dropna(subset=num_cols + ["roas_7d"])
    df = df[df["cost"] > 0]

    # One-hot encode para las categóricas
    cat_cols = ["campaign_id", "source_id"]
    df_cat = pd.get_dummies(df[cat_cols], prefix=cat_cols)

    # Construir matriz de features X
    X_num = df[num_cols]
    X = pd.concat([X_num, df_cat], axis=1)

    # Asegurar tipo float32
    X = X.astype(np.float32)
    y = df["roas_7d"].astype(np.float32).values

    print("Forma de X:", X.shape)
    print("Primeras columnas de X:", list(X.columns)[:10])

    # 2) Convertir a tensores
    X_tensor = torch.from_numpy(X.values)
    y_tensor = torch.from_numpy(y)

    # 3) Train / test split
    n = len(df)
    idx = np.arange(n)
    rng = np.random.default_rng(42)
    rng.shuffle(idx)

    split = int(0.8 * n)
    train_idx = idx[:split]
    test_idx = idx[split:]

    X_train = X_tensor[train_idx]
    y_train = y_tensor[train_idx]
    X_test = X_tensor[test_idx]
    y_test = y_tensor[test_idx]

    train_ds = TensorDataset(X_train, y_train)
    test_ds = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    input_dim = X_train.shape[1]

    # 4) Definir un modelo MLP muy simple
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

    model = MLP(input_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    def eval_mse(loader):
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                preds = model(xb)
                loss = loss_fn(preds, yb)
                total_loss += loss.item() * len(yb)
        return total_loss / len(loader.dataset)

    # 5) Loop de entrenamiento
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)

        train_mse = total_loss / len(train_loader.dataset)
        test_mse = eval_mse(test_loader)
        print(f"Epoch {epoch:02d} | train_MSE={train_mse:.4f} | test_MSE={test_mse:.4f}")

    # 6) Guardar modelo
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "feature_names": list(X.columns),
            "num_cols": num_cols,
            "cat_dummy_cols": list(df_cat.columns),
        },
        "roas_regressor_simple.pt",
    )

    print("✅ Entrenamiento terminado. Modelo guardado en roas_regressor_simple.pt")

