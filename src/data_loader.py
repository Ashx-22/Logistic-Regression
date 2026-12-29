
from pathlib import Path
import pandas as pd


# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define dataset location
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "E Commerce Dataset.xlsx"
)


def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    # Check available Excel sheets
    excel_file = pd.ExcelFile(DATA_PATH)

    print("Available sheets:", excel_file.sheet_names)

    # Load the primary customer dataset
    df = pd.read_excel(
        DATA_PATH,
        sheet_name="E Comm"
    )

    print("\nDataset loaded successfully!")

    return df


if __name__ == "__main__":

    df = load_dataset()

    print("\nDataset Shape:", df.shape)

    print("\nFirst 5 Records:")
    print(df.head())
