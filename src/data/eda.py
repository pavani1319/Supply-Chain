import logging
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths configuration (project root two levels up)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "supply_chain_clean.csv"
IMAGES_DIR = PROJECT_ROOT / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = PROJECT_ROOT / "reports" / "EDA_REPORT.md"

# ---------------------------------------------------------------------------
# Logger – mirrors the cleaning script
# ---------------------------------------------------------------------------
LOG_FILE = PROJECT_ROOT / "logs" / "eda.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

def load_cleaned() -> pd.DataFrame:
    logging.info(f"Loading cleaned data from {CLEANED_CSV}")
    return pd.read_csv(CLEANED_CSV, parse_dates=["Date"])

def save_plot(fig, filename: str):
    path = IMAGES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved plot {filename}")
    return path

def daily_demand(df: pd.DataFrame):
    daily = df.groupby(df["Date"].dt.date)["Units_Sold"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily["Date"], daily["Units_Sold"], marker="o", linewidth=1)
    ax.set_title("Daily Units Sold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units Sold")
    fig.autofmt_xdate()
    return save_plot(fig, "daily_demand.png"), daily

def inventory_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(df["Inventory_Level"], bins=30, kde=True, ax=ax)
    ax.set_title("Inventory Level Distribution")
    return save_plot(fig, "inventory_distribution.png")

def stockout_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.countplot(x="Stockout_Flag", data=df, ax=ax)
    ax.set_title("Stockout Flag Distribution")
    return save_plot(fig, "stockout_distribution.png")

def demand_by_region(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(x="Region", y="Units_Sold", data=df, ax=ax)
    ax.set_title("Units Sold by Region")
    return save_plot(fig, "demand_by_region.png")

def demand_by_sku(df: pd.DataFrame):
    top_skus = (
        df.groupby("SKU_ID")["Units_Sold"].sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x="Units_Sold", y="SKU_ID", data=top_skus, ax=ax)
    ax.set_title("Top 10 SKUs by Total Units Sold")
    return save_plot(fig, "demand_by_sku.png"), top_skus

def inventory_vs_reorder(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x="Reorder_Point", y="Inventory_Level", data=df, ax=ax)
    ax.set_title("Inventory Level vs Reorder Point")
    return save_plot(fig, "inventory_vs_reorder_point.png")

def lead_time_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(df["Supplier_Lead_Time_Days"], bins=20, kde=True, ax=ax)
    ax.set_title("Supplier Lead Time Distribution (Days)")
    return save_plot(fig, "lead_time_distribution.png")

def order_quantity_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(df["Order_Quantity"], bins=30, kde=True, ax=ax)
    ax.set_title("Order Quantity Distribution")
    return save_plot(fig, "order_quantity_distribution.png")

def price_vs_demand(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x="Unit_Price", y="Units_Sold", data=df, ax=ax)
    ax.set_title("Unit Price vs Units Sold")
    return save_plot(fig, "price_vs_demand.png")

def promotion_vs_demand(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(x="Promotion_Flag", y="Units_Sold", data=df, ax=ax)
    ax.set_title("Units Sold by Promotion Flag (0/1)")
    return save_plot(fig, "promotion_vs_demand.png")

def generate_report(stats: dict, image_paths: dict):
    lines = []
    lines.append("# Exploratory Data Analysis Report\n")
    lines.append(f"**Rows:** {stats['num_rows']:,}\n")
    lines.append(f"**Columns:** {stats['num_columns']:,}\n")
    lines.append("## Data Types\n")
    for col, dtype in stats['dtypes'].items():
        lines.append(f"- {col}: {dtype}\n")
    lines.append("\n## Missing Values\n")
    for col, cnt in stats['missing'].items():
        if cnt:
            lines.append(f"- {col}: {cnt}\n")
    lines.append("\n## Duplicate Rows\n")
    lines.append(f"{stats['duplicate_rows']} duplicates found (removed during cleaning).\n")
    lines.append("\n## Generated Charts\n")
    for name, path in image_paths.items():
        rel_path = path.relative_to(PROJECT_ROOT)
        lines.append(f"![{name}]({rel_path.as_posix()})\n")
    lines.append("\n*Report generated automatically by `src/data/eda.py`.*\n")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logging.info(f"EDA report written to {REPORT_PATH}")

def main():
    df = load_cleaned()
    # Basic stats
    stats = {
        "num_rows": len(df),
        "num_columns": len(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": df.isnull().sum().to_dict(),
        "duplicate_rows": df.duplicated().sum(),
    }
    # Generate plots and collect their paths
    image_paths = {}
    image_paths["daily_demand"] = daily_demand(df)[0]
    image_paths["inventory_distribution"] = inventory_distribution(df)
    image_paths["stockout_distribution"] = stockout_distribution(df)
    image_paths["demand_by_region"] = demand_by_region(df)
    image_paths["demand_by_sku"] = demand_by_sku(df)[0]
    image_paths["inventory_vs_reorder_point"] = inventory_vs_reorder(df)
    image_paths["lead_time_distribution"] = lead_time_distribution(df)
    image_paths["order_quantity_distribution"] = order_quantity_distribution(df)
    image_paths["price_vs_demand"] = price_vs_demand(df)
    image_paths["promotion_vs_demand"] = promotion_vs_demand(df)
    # Write markdown report
    generate_report(stats, image_paths)

if __name__ == "__main__":
    main()
