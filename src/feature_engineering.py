
import pandas as pd


def create_features(df):
    """Create new features for Airline Passenger Satisfaction."""

    df = df.copy()

    # Service-related columns
    service_columns = [
        "In-flight Wifi Service",
        "Ease of Online Booking",
        "Seat Comfort",
        "Food and Drink"
    ]

    # Create Service Score
    if all(col in df.columns for col in service_columns):
        df["Service_Score"] = df[service_columns].sum(axis=1)
        print("Service_Score created successfully!")

    # Create Delay Difference
    if (
        "Arrival Delay" in df.columns
        and "Departure Delay" in df.columns
    ):
        df["Delay_Difference"] = (
            df["Arrival Delay"] - df["Departure Delay"]
        )
        print("Delay_Difference created successfully!")

    print("Feature engineering completed!")
    print("Updated dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    from data_ingestion import load_data
    from data_preprocessing import preprocess_data

    df = load_data()
    df = preprocess_data(df)
    df = create_features(df)

    print(df.head())
