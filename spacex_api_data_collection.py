"""
SpaceX Falcon 9 - Data Collection via SpaceX REST API
IBM Applied Data Science Capstone - Slide 3

Uses bulk endpoints to fetch all lookup tables in one request each,
then joins locally — much faster than one request per launch record.
"""

import requests
import pandas as pd

BASE = "https://api.spacexdata.com/v4"

# ── Fetch all lookup tables in bulk ───────────────────────────────────────────

def fetch_all(endpoint):
    resp = requests.get(f"{BASE}/{endpoint}", timeout=30)
    resp.raise_for_status()
    return {item["id"]: item for item in resp.json()}


def collect_spacex_data():
    print("Fetching bulk lookup tables …")
    rockets    = fetch_all("rockets")
    launchpads = fetch_all("launchpads")
    payloads   = fetch_all("payloads")
    cores      = fetch_all("cores")
    print("  rockets / launchpads / payloads / cores loaded")

    print("Fetching past launches …")
    launches = requests.get(f"{BASE}/launches/past", timeout=30).json()
    print(f"  {len(launches)} total past launches")

    # Falcon 9 rocket ID (v1.2) — filter to single-core Falcon 9 only
    FALCON9_ID = "5e9d0d95eda69973a809d1ec"
    f9 = [l for l in launches if l.get("rocket") == FALCON9_ID
          and len(l.get("cores", [])) == 1]
    print(f"  {len(f9)} Falcon 9 single-core launches kept")

    records = []
    for l in f9:
        # ── Rocket ──────────────────────────────────────────────────────────
        rocket = rockets.get(l["rocket"], {})

        # ── Launchpad ────────────────────────────────────────────────────────
        pad = launchpads.get(l["launchpad"], {})

        # ── First payload ────────────────────────────────────────────────────
        payload_ids = l.get("payloads", [])
        payload = payloads.get(payload_ids[0], {}) if payload_ids else {}

        # ── Core ─────────────────────────────────────────────────────────────
        core_entry = l["cores"][0]
        core = cores.get(core_entry.get("core", ""), {})

        # Landing outcome string
        ls = core_entry.get("landing_success")
        lt = core_entry.get("landing_type", "")
        outcome = f"{ls} {lt}".strip()

        records.append({
            "flight_number":   l["flight_number"],
            "date_utc":        l["date_utc"],
            "launch_site":     pad.get("full_name", ""),
            "latitude":        pad.get("latitude"),
            "longitude":       pad.get("longitude"),
            "version_booster": rocket.get("name", ""),
            "payload":         payload.get("name", ""),
            "payload_mass":    payload.get("mass_kg"),
            "orbit":           payload.get("orbit", ""),
            "customer":        (payload.get("customers") or [""])[0],
            "serial":          core.get("serial", ""),
            "block":           core.get("block"),
            "reused_count":    core.get("reuse_count"),
            "reused":          core_entry.get("reused"),
            "flights":         core_entry.get("flight"),
            "gridfins":        core_entry.get("gridfins"),
            "legs":            core_entry.get("legs"),
            "landing_pad":     core_entry.get("landpad", ""),
            "outcome":         outcome,
            "success":         l.get("success"),
        })

    df = pd.DataFrame(records)

    # ── Post-processing ────────────────────────────────────────────────────────
    df["date_utc"] = pd.to_datetime(df["date_utc"])
    df["date"]     = df["date_utc"].dt.date

    # Binary landing class: 1 = success
    df["class"] = df["outcome"].apply(lambda o: 1 if "True" in str(o) else 0)

    # Fill missing payload mass with column mean
    df["payload_mass"] = df["payload_mass"].fillna(df["payload_mass"].mean())

    df = df.sort_values("date_utc").reset_index(drop=True)

    print(f"  Dataset shape: {df.shape}")
    print(f"  Landing success rate: {df['class'].mean():.1%}")

    df.to_csv("dataset_part_1.csv", index=False)
    print("  Saved → dataset_part_1.csv")
    return df


if __name__ == "__main__":
    df = collect_spacex_data()
    print(df[["flight_number", "date", "launch_site",
              "payload_mass", "orbit", "version_booster", "class"]].head(10).to_string())
