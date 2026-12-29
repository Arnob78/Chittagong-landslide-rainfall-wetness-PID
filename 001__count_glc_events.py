import sys
import pandas as pd

df = pd.read_csv(sys.argv[1], low_memory=False)
df["date"] = pd.to_datetime(df["event_date"], errors="coerce", format="mixed")
df["year"] = df["date"].dt.year
print("Total records:", len(df), "| date range:", df["date"].min(), "->", df["date"].max())
print("\nTrigger values:", df["landslide_trigger"].value_counts().head(8).to_dict())
print("Location accuracy:", df["location_accuracy"].value_counts().to_dict())

rain = df["landslide_trigger"].fillna("").str.lower().isin(
    ["rain", "downpour", "continuous_rain", "monsoon", "tropical_cyclone", "flooding", "snowfall_snowmelt"]) | \
    df["landslide_trigger"].fillna("").str.lower().str.contains("rain|monsoon|cyclone|downpour")

lat, lon = df["latitude"], df["longitude"]
regions = {
    "CHT / SE Bangladesh (box)": (lat.between(20.5, 23.9)) & (lon.between(91.2, 92.8)),
    "Bangladesh (country)": df["country_name"].eq("Bangladesh"),
    "NE India (7 states + Sikkim)": df["country_name"].eq("India") & df["admin_division_name"].isin(
        ["Mizoram", "Tripura", "Meghalaya", "Manipur", "Nagaland", "Assam", "Arunachal Pradesh", "Sikkim"]),
    "Darjeeling-Sikkim box": lat.between(26.5, 28.2) & lon.between(87.9, 89.0),
    "Nepal": df["country_name"].eq("Nepal"),
    "Japan": df["country_name"].eq("Japan"),
}
regions["BD + NE India combined"] = regions["Bangladesh (country)"] | regions["NE India (7 states + Sikkim)"]

for name, m in regions.items():
    sub = df[m & rain]
    good = sub["location_accuracy"].isin(["exact", "1km", "5km"])
    print(f"\n=== {name}: {m.sum()} all, {len(sub)} rain-triggered, {good.sum()} rain & loc<=5km, "
          f"unique dates={sub['date'].dt.date.nunique()}")
    print("  by year:", sub["year"].value_counts().sort_index().astype(int).to_dict())
    print("  months:", sub["date"].dt.month.value_counts().sort_index().to_dict())
