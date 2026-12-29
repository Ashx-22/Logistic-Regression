
from pathlib import Path

from src.data_loader import load_dataset, PROJECT_ROOT
from src.preprocessing import clean_dataset


def save_cleaned_data():

    df = load_dataset()

    cleaned_df = clean_dataset(df)

    output_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "cleaned_customer_data.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cleaned_df.to_csv(
        output_path,
        index=False
    )

    print("\nCleaned dataset saved successfully!")
    print("Location:", output_path)


if __name__ == "__main__":
    save_cleaned_data()
