import numpy as np
import pandas as pd
from pathlib import Path

# =========================
# CONFIGURACIÓN BÁSICA
# =========================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Número de días simulados
N_DAYS = 180

# Campañas y fuentes (puedes cambiar/añadir)
CAMPAIGNS = ["C1_Grimace_AT", "C2_Grimace_DE", "C3_Generic_AT"]
SOURCES   = ["facebook", "google", "tiktok"]

COUNTRIES = ["AT", "DE", "IT", "ES"]
DEVICES   = ["ios", "android"]
APP_VERSIONS = ["1.0.0", "1.1.0", "1.2.0"]

# Directorio de salida
OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


# =========================
# 1. GENERAR events_raw
# =========================
def simulate_events():
    """
    Genera una tabla a nivel de evento con el esquema:
    event_timestamp, user_id, campaign_id, source_id, event_type,
    cost, revenue, country, device_type, app_version
    """
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=N_DAYS, freq="D")

    rows = []
    user_counter = 0
    rng = np.random.default_rng(RANDOM_SEED)

    # Parámetros base de rendimiento por fuente
    base_ctr = {  # click-through-rate
        "facebook": 0.02,
        "google":  0.03,
        "tiktok":  0.015,
    }
    base_conv = {  # purchase rate dado un click
        "facebook": 0.05,
        "google":  0.07,
        "tiktok":  0.04,
    }
    revenue_per_purchase = {
        "facebook": 25.0,
        "google":  30.0,
        "tiktok":  20.0,
    }

    for d in dates:
        for c in CAMPAIGNS:
            for s in SOURCES:
                # Presupuesto diario aproximado por combinación campaña-fuente
                daily_budget = rng.uniform(200, 800)

                # CPM (cost per 1000 impressions)
                cpm = rng.uniform(3, 10)  # euros por 1000 impresiones
                impressions = int((daily_budget / cpm) * 1000)

                # Clics y compras
                ctr = base_ctr[s] * rng.uniform(0.8, 1.2)
                conv_rate = base_conv[s] * rng.uniform(0.8, 1.2)

                clicks = rng.binomial(impressions, ctr) if impressions > 0 else 0
                purchases = rng.binomial(clicks, conv_rate) if clicks > 0 else 0
                installs = int(clicks * rng.uniform(0.4, 0.9))  # installs aproximados

                # Coste total real (puede diferir un poco del presupuesto)
                total_cost_impressions = impressions * (cpm / 1000.0)
                # Puedes añadir algo de coste por click si quieres
                cost_per_click = rng.uniform(0.01, 0.05)
                total_cost_clicks = clicks * cost_per_click
                total_cost = total_cost_impressions + total_cost_clicks

                # Revenue total
                total_revenue = purchases * revenue_per_purchase[s]

                # Repartir el coste de impresiones por evento
                cost_per_impression_event = (
                    total_cost_impressions / impressions if impressions > 0 else 0.0
                )

                # =========================
                # Crear eventos de IMPRESSION
                # =========================
                for _ in range(impressions):
                    user_counter += 1
                    user_id = f"U{user_counter}"

                    rows.append({
                        "event_timestamp": d + pd.to_timedelta(rng.integers(0, 24*60*60), unit="s"),
                        "user_id": user_id,
                        "campaign_id": c,
                        "source_id": s,
                        "event_type": "impression",
                        "cost": cost_per_impression_event,
                        "revenue": 0.0,
                        "country": rng.choice(COUNTRIES),
                        "device_type": rng.choice(DEVICES),
                        "app_version": rng.choice(APP_VERSIONS),
                    })

                # =========================
                # Crear eventos de CLICK
                # =========================
                for _ in range(clicks):
                    user_counter += 1
                    user_id = f"U{user_counter}"

                    rows.append({
                        "event_timestamp": d + pd.to_timedelta(rng.integers(0, 24*60*60), unit="s"),
                        "user_id": user_id,
                        "campaign_id": c,
                        "source_id": s,
                        "event_type": "click",
                        "cost": cost_per_click,   # si no quieres coste aquí, pon 0.0
                        "revenue": 0.0,
                        "country": rng.choice(COUNTRIES),
                        "device_type": rng.choice(DEVICES),
                        "app_version": rng.choice(APP_VERSIONS),
                    })

                # =========================
                # Crear eventos de INSTALL
                # =========================
                for _ in range(installs):
                    user_counter += 1
                    user_id = f"U{user_counter}"

                    rows.append({
                        "event_timestamp": d + pd.to_timedelta(rng.integers(0, 24*60*60), unit="s"),
                        "user_id": user_id,
                        "campaign_id": c,
                        "source_id": s,
                        "event_type": "install",
                        "cost": 0.0,
                        "revenue": 0.0,
                        "country": rng.choice(COUNTRIES),
                        "device_type": rng.choice(DEVICES),
                        "app_version": rng.choice(APP_VERSIONS),
                    })

                # =========================
                # Crear eventos de PURCHASE
                # =========================
                revenue_per_event = (
                    total_revenue / purchases if purchases > 0 else 0.0
                )

                for _ in range(purchases):
                    user_counter += 1
                    user_id = f"U{user_counter}"

                    rows.append({
                        "event_timestamp": d + pd.to_timedelta(rng.integers(0, 24*60*60), unit="s"),
                        "user_id": user_id,
                        "campaign_id": c,
                        "source_id": s,
                        "event_type": "purchase",
                        "cost": 0.0,
                        "revenue": revenue_per_event,
                        "country": rng.choice(COUNTRIES),
                        "device_type": rng.choice(DEVICES),
                        "app_version": rng.choice(APP_VERSIONS),
                    })

    df = pd.DataFrame(rows)
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"])
    return df


# =========================
# 2. AGREGAR A NIVEL DIARIO (BASE PARA ROAS_7D)
# =========================
def aggregate_daily(events: pd.DataFrame) -> pd.DataFrame:
    # Añadir columna date (día)
    events["date"] = events["event_timestamp"].dt.date

    def count_event_type(df, etype):
        return (df["event_type"] == etype).sum()

    grouped = (
        events
        .groupby(["date", "campaign_id", "source_id"], as_index=False)
        .apply(
            lambda g: pd.Series({
                "cost": g["cost"].sum(),
                "revenue": g["revenue"].sum(),
                "impressions": count_event_type(g, "impression"),
                "clicks": count_event_type(g, "click"),
                "installs": count_event_type(g, "install"),
                "purchases": count_event_type(g, "purchase"),
                "country_mode": g["country"].mode().iloc[0] if not g["country"].mode().empty else None,
                "device_mode": g["device_type"].mode().iloc[0] if not g["device_type"].mode().empty else None,
            })
        )
        .reset_index(drop=True)
    )

    grouped["date"] = pd.to_datetime(grouped["date"])
    return grouped


# =========================
# 3. VENTANA 7D → roas_7d_aggregate
# =========================
def compute_7d_aggregate(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.sort_values(["campaign_id", "source_id", "date"])

    # Usamos groupby + rolling de 7 días
    daily = daily.set_index("date")
    agg_7d = (
        daily
        .groupby(["campaign_id", "source_id"])
        .rolling("7D")
        [["cost", "revenue", "impressions", "clicks", "installs", "purchases"]]
        .sum()
        .reset_index()
    )

    agg_7d["roas_7d"] = agg_7d["revenue"] / agg_7d["cost"].replace(0, np.nan)

    # Recuperar country_mode y device_mode del último día de la ventana
    # (join con daily original)
    daily_reset = daily.reset_index()
    agg_7d = agg_7d.merge(
        daily_reset[["date", "campaign_id", "source_id", "country_mode", "device_mode"]],
        on=["date", "campaign_id", "source_id"],
        how="left"
    )

    return agg_7d


# =========================
# 4. CREAR environment_state
# =========================
def build_environment_state(agg_7d: pd.DataFrame, daily_budget: float = 1000.0) -> pd.DataFrame:
    df = agg_7d.copy()
    df = df.sort_values(["campaign_id", "source_id", "date"])

    # Tasas
    df["click_rate_7d"] = df["clicks"] / df["impressions"].replace(0, np.nan)
    df["conversion_rate_7d"] = df["purchases"] / df["clicks"].replace(0, np.nan)

    # Presupuesto diario (puedes hacerlo variable si quieres)
    df["budget_today"] = daily_budget

    # Acción y recompensa del día anterior (para RL)
    df["action_last_day"] = (
        df.groupby(["campaign_id", "source_id"])["roas_7d"]
        .shift(1)
        .fillna(1.0)  # se puede interpretar como % presupuesto asignado ayer (proxy)
    )

    df["reward_last_day"] = (
        df.groupby(["campaign_id", "source_id"])["roas_7d"]
        .shift(1)
    )

    return df


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("Simulando eventos...")
    events_raw = simulate_events()
    events_path = OUTPUT_DIR / "events_raw.csv"
    events_raw.to_csv(events_path, index=False)
    print(f"Guardado: {events_path} (filas: {len(events_raw)})")

    print("Agregando a nivel diario...")
    daily = aggregate_daily(events_raw)

    print("Calculando ventana 7D...")
    roas_7d_agg = compute_7d_aggregate(daily)
    roas_7d_path = OUTPUT_DIR / "roas_7d_aggregate.parquet"
    roas_7d_agg.to_parquet(roas_7d_path, index=False)
    print(f"Guardado: {roas_7d_path} (filas: {len(roas_7d_agg)})")

    print("Construyendo environment_state...")
    env_state = build_environment_state(roas_7d_agg, daily_budget=1000.0)
    env_state_path = OUTPUT_DIR / "environment_state.parquet"
    env_state.to_parquet(env_state_path, index=False)
    print(f"Guardado: {env_state_path} (filas: {len(env_state)})")

    print("✅ Listo. Ya tienes los 3 datasets base para el proyecto.")

