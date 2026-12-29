
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer


def clean_dataset(df):

    data = df.copy()

    print("Starting data cleaning...")

    # 1. Remove duplicate records
    duplicate_count = data.duplicated().sum()

    data = data.drop_duplicates()

    print(f"Duplicates removed: {duplicate_count}")

    # 2. Convert numeric-looking columns
    # Some numerical values may be stored as strings.
    for column in data.columns:

        if data[column].dtype == "object":

            converted = pd.to_numeric(
                data[column],
                errors="coerce"
            )

            valid_count = data[column].notna().sum()

            if valid_count > 0:
                conversion_ratio = (
                    converted.notna().sum() / valid_count
                )

                if conversion_ratio >= 0.90:
                    data[column] = converted

    # 3. Handle missing target values
    target = "Churn"

    if target not in data.columns:
        raise ValueError("Churn target column not found!")

    missing_targets = data[target].isnull().sum()

    data = data.dropna(subset=[target])

    print(f"Rows removed due to missing target: {missing_targets}")

    # 4. Separate numerical and categorical columns
    numerical_columns = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # 5. Handle missing numerical values
    numerical_imputer = SimpleImputer(strategy="median")

    for column in numerical_columns:

        if column != target and data[column].isnull().any():

            data[column] = numerical_imputer.fit_transform(
                data[[column]]
            ).ravel()

    # 6. Handle missing categorical values
    for column in categorical_columns:

        if column != target and data[column].isnull().any():

            data[column] = data[column].fillna(
                data[column].mode()[0]
            )

    print("\nCleaning completed!")

    print("\nRemaining missing values:")
    print(data.isnull().sum())

    return data


if __name__ == "__main__":

    from src.data_loader import load_dataset

    df = load_dataset()

    cleaned_df = clean_dataset(df)

    print("\nOriginal shape:", df.shape)
    print("Cleaned shape:", cleaned_df.shape)
        