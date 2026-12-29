
from src.data_loader import load_dataset


def inspect_dataset():

    df = load_dataset()

    print("\n" + "=" * 50)
    print("DATASET OVERVIEW")
    print("=" * 50)

    # Dataset dimensions
    print("\nDataset Shape:", df.shape)

    # Column names
    print("\nColumn Names:")
    for column in df.columns:
        print(column)

    # Data types
    print("\nData Types:")
    print(df.dtypes)

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Rows:", df.duplicated().sum())

    # Statistical summary
    print("\nStatistical Summary:")
    print(df.describe(include="all").T)

    # Target distribution
    print("\nChurn Distribution:")
    print(df["Churn"].value_counts())

    print("\nChurn Percentage:")
    print(
        df["Churn"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


if __name__ == "__main__":
    inspect_dataset()

