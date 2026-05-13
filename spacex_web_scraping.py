"""
SpaceX Falcon 9 - Data Collection via Web Scraping (Wikipedia)
IBM Applied Data Science Capstone - Slide 4

Scrapes the Falcon 9 and Falcon Heavy launch records table from:
  https://en.wikipedia.org/wiki/List_of_Falcon_9_and_Falcon_Heavy_launches
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import unicodedata

WIKI_URL = (
    "https://en.wikipedia.org/wiki/"
    "List_of_Falcon_9_and_Falcon_Heavy_launches"
)

# ── Column headers we care about (order matches Wikipedia table) ───────────────
COLUMNS = [
    "Flight No.",
    "Date and time (UTC)",
    "Version, Booster",
    "Launch site",
    "Payload",
    "Payload mass",
    "Orbit",
    "Customer",
    "Launch outcome",
    "Booster landing",
]


# ── Utilities ─────────────────────────────────────────────────────────────────

def clean_text(cell):
    """Strip footnotes, newlines, and extra whitespace from a cell."""
    text = cell.get_text(separator=" ")
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"\[.*?\]", "", text)   # remove [1], [a], etc.
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_date(text):
    """Return the date portion (YYYY-MM-DD) from a date-time cell."""
    match = re.search(r"\d{4}-\d{2}-\d{2}", text)
    return match.group(0) if match else text


def extract_payload_mass(text):
    """Return numeric kg value from payload mass cell."""
    match = re.search(r"([\d,]+)\s*kg", text)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def standardise_landing(text):
    """Simplify booster landing outcome to Success/Failure/No attempt."""
    text_lower = text.lower()
    if any(w in text_lower for w in ["success", "succeeded"]):
        return "Success"
    if any(w in text_lower for w in ["failure", "failed", "lost", "destroyed"]):
        return "Failure"
    if any(w in text_lower for w in ["no attempt", "not attempted", "expended"]):
        return "No attempt"
    return text.split("\n")[0].strip() or "Unknown"


# ── Scraping logic ─────────────────────────────────────────────────────────────

def scrape_launch_tables(soup):
    """
    Wikipedia stores each year's launches in a separate wikitable.
    Returns a list of dicts, one per Falcon 9 launch row.
    """
    records = []
    tables  = soup.find_all("table", {"class": "wikitable"})
    print(f"  Found {len(tables)} wikitable(s) on the page")

    for table in tables:
        rows = table.find_all("tr")
        if len(rows) < 3:
            continue  # skip tiny/header-only tables

        # Detect column positions from the first header row
        header_row = rows[0]
        headers = [clean_text(th) for th in header_row.find_all(["th", "td"])]

        # We only process tables that look like launch record tables
        if not any("flight" in h.lower() for h in headers):
            continue

        for row in rows[1:]:
            cells = row.find_all(["td", "th"])
            if len(cells) < 8:
                continue

            # Skip pure header rows inside the table body
            if all(c.name == "th" for c in cells):
                continue

            texts = [clean_text(c) for c in cells]

            # Pad or trim to expected column count
            while len(texts) < len(COLUMNS):
                texts.append("")

            record = {
                "flight_no":      texts[0],
                "date":           extract_date(texts[1]),
                "booster_version":texts[2],
                "launch_site":    texts[3],
                "payload":        texts[4],
                "payload_mass_kg":extract_payload_mass(texts[5]),
                "orbit":          texts[6],
                "customer":       texts[7],
                "launch_outcome": texts[8] if len(texts) > 8 else "",
                "booster_landing":standardise_landing(texts[9]) if len(texts) > 9 else "",
            }

            # Skip Falcon Heavy rows (they have 3 cores)
            if "heavy" in record["booster_version"].lower():
                continue

            # Skip obviously empty rows
            if not record["flight_no"] or not re.search(r"\d", record["flight_no"]):
                continue

            records.append(record)

    return records


def scrape_wikipedia():
    print(f"Fetching Wikipedia page …\n  {WIKI_URL}")
    headers = {"User-Agent": "Mozilla/5.0 (educational scraping project)"}
    resp    = requests.get(WIKI_URL, headers=headers, timeout=30)
    resp.raise_for_status()

    soup    = BeautifulSoup(resp.text, "html.parser")
    records = scrape_launch_tables(soup)
    print(f"  Extracted {len(records)} Falcon 9 launch records")

    df = pd.DataFrame(records)

    # ── Post-processing ────────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Binary class: 1 = booster landed successfully
    df["class"] = df["booster_landing"].apply(
        lambda x: 1 if x == "Success" else 0
    )

    # Normalise launch site names (strip trailing whitespace/punctuation)
    df["launch_site"] = df["launch_site"].str.strip().str.replace(r"\s+", " ", regex=True)

    df = df.sort_values("date").reset_index(drop=True)

    print(f"  Dataset shape: {df.shape}")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Landing success rate: {df['class'].mean():.1%}")

    df.to_csv("dataset_part_2_webscraping.csv", index=False)
    print("  Saved → dataset_part_2_webscraping.csv")
    return df


# ── Quick sanity checks ────────────────────────────────────────────────────────

def summarise(df):
    def p(text):
        print(text.encode("ascii", errors="replace").decode("ascii"))

    p("\n-- Launch sites --")
    p(df["launch_site"].value_counts().to_string())
    p("\n-- Booster landing outcomes --")
    p(df["booster_landing"].value_counts().to_string())
    p("\n-- Orbit types (top 10) --")
    p(df["orbit"].value_counts().head(10).to_string())
    p("\n-- Sample rows --")
    p(df[["flight_no", "date", "launch_site",
          "payload_mass_kg", "orbit", "class"]].head(10).to_string())


if __name__ == "__main__":
    df = scrape_wikipedia()
    summarise(df)
