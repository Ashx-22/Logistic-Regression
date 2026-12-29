
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_dataset


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def churn_distribution(df):

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="Churn",
        hue="Churn",
        palette="Set2",
        legend=False
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn (0 = Retained, 1 = Churned)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_distribution.png",
        dpi=300
    )

    plt.show()


def numerical_distributions(df):

    numerical_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    for column in numerical_columns:

        plt.figure(figsize=(7, 4))

        sns.histplot(
            data=df,
            x=column,
            kde=True,
            bins=30
        )

        plt.title(f"Distribution of {column}")

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / f"{column}_distribution.png",
            dpi=300
        )

        plt.close()


def correlation_analysis(df):

    numerical_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        numerical_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":

    df = load_dataset()

    churn_distribution(df)

    numerical_distributions(df)

    correlation_analysis(df)

    print("EDA completed successfully!")
    print(f"Visualizations saved in: {FIGURE_DIR}")
