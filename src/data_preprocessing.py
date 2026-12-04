
import pandas as pd


def preprocess_data(df):
    """Clean the Airline Passenger Satisfaction dataset."""

    df = df.copy()

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Clean text columns
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.strip()

    # Replace empty strings with missing values
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # Check target column
    if "Satisfaction" not in df.columns:
        raise ValueError(
            "Target column 'Satisfaction' not found."
        )

    # Remove rows where target is missing
    df = df.dropna(subset=["Satisfaction"])

    # Handle Arrival Delay missing values
    if "Arrival Delay" in df.columns:
        df["Arrival Delay"] = pd.to_numeric(
            df["Arrival Delay"], errors="coerce"
        )
        df["Arrival Delay"] = df["Arrival Delay"].fillna(
            df["Arrival Delay"].median()
        )

    print("Data preprocessing completed!")
    print("Cleaned dataset shape:", df.shape)
    print("Missing values:\n", df.isnull().sum())

    return df


if __name__ == "__main__":
    from data_ingestion import load_data

    df = load_data()
    cleaned_df = preprocess_data(df)

    print(cleaned_df.head())
