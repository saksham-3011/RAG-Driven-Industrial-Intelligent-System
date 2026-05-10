import pandas as pd
import os


class DataLoader:

    def __init__(self, data_path):
        self.data_path = data_path

    def load_data(self):
        """
        Load AI4I predictive maintenance dataset
        """

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")

        df = pd.read_csv(self.data_path)

        # Remove unnecessary columns
        columns_to_drop = ["UDI", "Product ID"]
        df = df.drop(columns=columns_to_drop, errors="ignore")

        return df

    def get_sensor_features(self, df):

        sensor_features = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        # ensure only numeric data
        df = df[sensor_features].apply(pd.to_numeric, errors="coerce")

        # drop any rows with NaN (safety)
        df = df.dropna()

        return df