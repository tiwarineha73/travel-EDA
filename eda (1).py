"""
eda.py
------
Exploratory Data Analysis — Travel & Tourism Product Conversion
Dataset: Travel.csv (4,888 customer records, 20 features)
Generates 9 production-quality charts.

Usage:
    python src/eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings("ignore")

DATA_PATH  = "data/Travel.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})


# ── Load & Clean ───────────────────────────────────────────────────────────

def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    # Fix known spelling error in Gender column
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # Fill missing numerical values with median (robust to skew)
    num_cols = ["Age", "DurationOfPitch", "NumberOfFollowups",
                "PreferredPropertyStar", "NumberOfTrips",
                "NumberOfChildrenVisiting", "MonthlyIncome"]
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical with mode
    cat_cols = ["TypeofContact"]
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    print(f"[INFO] Loaded {len(df):,} rows, {df.shape[1]} columns")
    print(f"[INFO] Conversion rate: {df['ProdTaken'].mean()*100:.1f}%")
    return df


def save_fig(name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


# ── Plots ──────────────────────────────────────────────────────────────────

def plot_target_distribution(df):
    """Bar — product taken vs not taken (conversion rate)."""
    counts = df["ProdTaken"].value_counts()
    labels = ["Not Purchased (0)", "Purchased (1)"]
    colors = ["#E53935", "#43A047"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")
    ax.set_title("Product Purchase Distribution (Target Variable)")
    ax.set_ylabel("Number of Customers")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                f"{bar.get_height():,}\n({bar.get_height()/len(df)*100:.1f}%)",
                ha="center", fontsize=11, fontweight="bold")
    plt.tight_layout()
    save_fig("01_target_distribution.png")


def plot_age_income_distribution(df):
    """Histogram + KDE — age and monthly income distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(df["Age"], bins=30, kde=True, ax=axes[0], color="#1565C0")
    axes[0].set_title("Age Distribution")
    axes[0].set_xlabel("Age")
    axes[0].set_ylabel("Count")

    sns.histplot(df["MonthlyIncome"], bins=30, kde=True, ax=axes[1], color="#00796B")
    axes[1].set_title("Monthly Income Distribution")
    axes[1].set_xlabel("Monthly Income (₹)")
    axes[1].set_ylabel("Count")

    plt.suptitle("Customer Demographics", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_fig("02_age_income_distribution.png")


def plot_conversion_by_occupation(df):
    """Grouped bar — conversion rate by occupation."""
    occ = df.groupby("Occupation")["ProdTaken"].agg(["sum", "count"]).reset_index()
    occ.columns = ["Occupation", "Purchased", "Total"]
    occ["Conv_Rate"] = (occ["Purchased"] / occ["Total"] * 100).round(1)
    occ = occ.sort_values("Conv_Rate", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(occ["Occupation"], occ["Conv_Rate"],
                  color=sns.color_palette("Set2", len(occ)))
    ax.set_title("Conversion Rate by Occupation")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 60)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", fontsize=10)
    plt.tight_layout()
    save_fig("03_conversion_by_occupation.png")


def plot_conversion_by_marital_status(df):
    """Bar — conversion rate by marital status."""
    ms = df.groupby("MaritalStatus")["ProdTaken"].mean().mul(100).round(1)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(ms.index, ms.values,
                  color=["#7B1FA2", "#F57C00", "#0288D1"])
    ax.set_title("Conversion Rate by Marital Status")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_ylim(0, 60)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", fontsize=11, fontweight="bold")
    plt.tight_layout()
    save_fig("04_conversion_by_marital_status.png")


def plot_income_vs_conversion(df):
    """Box plot — monthly income by purchase status."""
    fig, ax = plt.subplots(figsize=(8, 5))
    df["Purchase_Label"] = df["ProdTaken"].map({0: "Not Purchased", 1: "Purchased"})
    sns.boxplot(data=df, x="Purchase_Label", y="MonthlyIncome",
                palette=["#E53935", "#43A047"], ax=ax)
    ax.set_title("Monthly Income Distribution by Purchase Status")
    ax.set_xlabel("")
    ax.set_ylabel("Monthly Income (₹)")
    plt.tight_layout()
    save_fig("05_income_vs_conversion.png")


def plot_product_pitched(df):
    """Stacked bar — product pitched vs conversion."""
    pp = df.groupby("ProductPitched")["ProdTaken"].agg(["sum", "count"]).reset_index()
    pp.columns = ["Product", "Purchased", "Total"]
    pp["Not_Purchased"] = pp["Total"] - pp["Purchased"]
    pp["Conv_Rate"] = (pp["Purchased"] / pp["Total"] * 100).round(1)
    pp = pp.sort_values("Conv_Rate", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(pp["Product"], pp["Not_Purchased"], label="Not Purchased", color="#FFCDD2")
    ax.bar(pp["Product"], pp["Purchased"], bottom=pp["Not_Purchased"],
           label="Purchased", color="#43A047")
    ax.set_title("Product Pitched vs Conversion")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    for i, row in pp.iterrows():
        ax.text(list(pp["Product"]).index(row["Product"]),
                row["Total"] + 10, f'{row["Conv_Rate"]}%',
                ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    save_fig("06_product_pitched_conversion.png")


def plot_pitch_duration_effect(df):
    """Box — pitch duration by purchase outcome."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="Purchase_Label", y="DurationOfPitch",
                palette=["#E53935", "#43A047"], ax=ax)
    ax.set_title("Pitch Duration vs Purchase Outcome")
    ax.set_xlabel("")
    ax.set_ylabel("Duration of Pitch (minutes)")
    plt.tight_layout()
    save_fig("07_pitch_duration_effect.png")


def plot_correlation_heatmap(df):
    """Heatmap — correlation of numerical features."""
    num_df = df.select_dtypes(include=np.number).drop(
        columns=["CustomerID"], errors="ignore"
    )
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(num_df.corr(), annot=True, cmap="OrRd",
                fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap — Numerical Features")
    plt.tight_layout()
    save_fig("08_correlation_heatmap.png")


def plot_city_tier_analysis(df):
    """Bar — avg trips and conversion rate by city tier."""
    ct = df.groupby("CityTier").agg(
        Avg_Trips=("NumberOfTrips", "mean"),
        Conv_Rate=("ProdTaken", "mean")
    ).reset_index()
    ct["Conv_Rate"] = (ct["Conv_Rate"] * 100).round(1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(ct["CityTier"].astype(str), ct["Avg_Trips"],
                color=["#1565C0", "#0288D1", "#4FC3F7"])
    axes[0].set_title("Avg Number of Trips by City Tier")
    axes[0].set_xlabel("City Tier")
    axes[0].set_ylabel("Avg Trips")

    axes[1].bar(ct["CityTier"].astype(str), ct["Conv_Rate"],
                color=["#43A047", "#66BB6A", "#A5D6A7"])
    axes[1].set_title("Conversion Rate by City Tier")
    axes[1].set_xlabel("City Tier")
    axes[1].set_ylabel("Conversion Rate (%)")
    for i, v in enumerate(ct["Conv_Rate"]):
        axes[1].text(i, v + 0.3, f"{v}%", ha="center", fontweight="bold")

    plt.suptitle("City Tier Analysis", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_fig("09_city_tier_analysis.png")


def print_summary(df):
    print("\n" + "=" * 50)
    print("  TRAVEL EDA — KEY STATS")
    print("=" * 50)
    print(f"  Total Records       : {len(df):,}")
    print(f"  Conversion Rate     : {df['ProdTaken'].mean()*100:.1f}%")
    print(f"  Avg Age             : {df['Age'].mean():.1f} yrs")
    print(f"  Avg Monthly Income  : ₹{df['MonthlyIncome'].mean():,.0f}")
    print(f"  Avg Pitch Duration  : {df['DurationOfPitch'].mean():.1f} min")
    top_occ = df.groupby('Occupation')['ProdTaken'].mean().idxmax()
    print(f"  Best Occupation     : {top_occ}")
    print("=" * 50)


def main():
    print("=" * 55)
    print("  Travel & Tourism EDA — Analysis Pipeline")
    print("=" * 55)
    df = load_and_clean()
    print_summary(df)
    print("\n[INFO] Generating plots...")
    plot_target_distribution(df)
    plot_age_income_distribution(df)
    plot_conversion_by_occupation(df)
    plot_conversion_by_marital_status(df)
    plot_income_vs_conversion(df)
    plot_product_pitched(df)
    plot_pitch_duration_effect(df)
    plot_correlation_heatmap(df)
    plot_city_tier_analysis(df)
    print(f"\n[DONE] All 9 plots saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
