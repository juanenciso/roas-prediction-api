import numpy as np
import pandas as pd
from pathlib import Path

# =============== CONFIGURACIÓN LIGERA ===============
np.random.seed(42)

N_DAYS = 30  # antes 180
CAMPAIGNS = ["C1_Grimace_AT", "C2_Grimace_DE"]
SOURCES   = ["facebook", "google"]

COUNTRIES = ["AT", "DE"]
DEVICES   = ["ios", "android"]

OUTPUT_DIR = Path("data_light")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def simulate_events():
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=N_DAYS, freq="D")

    rows = []
    user_counter = 0

    base_ctr = {"facebook": 0.02, "google": 0.03}
    base_conv = {"facebook": 0.05, "google": 0.07}
    rev_value = {"facebook": 20, "google": 25}

    for d in dates:
        for c in CAMPAIGNS:
            for s in SOURCES:

                # MUCHAS MENOS impresiones
                impressions = np.random.randint(200, 1500)

                ctr = base_ctr[s] * np.random.uniform(0.9, 1.1)
                conv = base_conv[s] * np.random.uniform(0.9, 1.1)

                clicks = np.random.binomial(impressions, ctr)
                purchases = np.random.binomial(clicks, conv)

                # Coste total simplificado
                cost = impressions * 0.002 + clicks * 0.01
                revenue = purchases * rev_value[s]

                # IMPRESSIONS
                for _ in range(impressions):
                    user_counter += 1
                    rows.append({
                        "event_timestamp": d,
                        "user_id": f"U{user_counter}",
                        "campaign_id": c,
                        "source_id": s,
                        "event_type": "impression",
                        "cost": 0.002,
                        "revenue": 0.0,
                        "country": np.random.choice(COUNTRIES),
                        "device_type": np.random.choice(DEVICES)
                    })

                # CLICKS
                for _ in range(clicks):
                    user_counter += 1
                    rows.append({
                        "event_timestamp": d,
                        "user_id": f"U{user_counter}",
                        "campaign_id": c,
                        "source_id": s,
                        "event_type": "click",
                        "cost": 0.01,
                        "revenue": 0.0,
                        "country": np.random.choice(COUNTRIES),
                        "device_type": np.random.choice(DEVICES)
                    })

                # PURCHASES
                if purchases > 0:
                    rev_per_event = revenue / purchases
                    for _ in range(purchases):
                        user_counter += 1
                        rows.append({
                            "event_timestamp": d,
                            "user_id": f"U{user_counter}",
                            "campaign_id": c,
                            "source_id": s,
                            "event_type": "purchase",
                            "cost": 0.0,
                            "revenue": rev_per_event,
                            "country": np.random.choice(COUNTRIES),
                            "device_type": np.random.choice(DEVICES)
                        })

    df = pd.DataFrame(rows)
    return df


def aggregate_daily(df):
    df["date"] = pd.to_datetime(df["event_timestamp"]).dt.date

    daily = (
        df.groupby(["date", "campaign_id", "source_id"])
        .agg(
            cost=("cost", "sum"),
            revenue=("revenue", "sum"),
            impressions=("event_type", lambda x: (x == "impression").sum()),
            clicks=("event_type", lambda x: (x == "click").sum()),
            purchases=("event_type", lambda x: (x == "purchase").sum()),
        )
        .reset_index()
    )

    return daily


def compute_7d_agg(daily):
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["campaign_id", "source_id", "date"])
    daily = daily.set_index("date")

    agg = (
        daily.groupby(["campaign_id", "source_id"])
        .rolling("7D")
        [["cost", "revenue", "impressions", "clicks", "purchases"]]
        .sum()
        .reset_index()
    )

    agg["roas_7d"] = agg["revenue"] / agg["cost"].replace(0, np.nan)
    return agg


if __name__ == "__main__":
    print("Generando dataset ligero...")

    events = simulate_events()
    events.to_csv(OUTPUT_DIR / "events_light.csv", index=False)
    print("✓ events_light.csv listo")

    daily = aggregate_daily(events)
    daily.to_csv(OUTPUT_DIR / "daily_light.csv", index=False)
    print("✓ daily_light.csv listo")

    agg7d = compute_7d_agg(daily)
    agg7d.to_csv(OUTPUT_DIR / "roas_7d_light.csv", index=False)
    print("✓ roas_7d_light.csv listo")

    print("🎉 Dataset ligero generado sin problemas.")

