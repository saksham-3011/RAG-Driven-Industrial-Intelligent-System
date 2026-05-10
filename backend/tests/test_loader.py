from predictive_module.data_loader import DataLoader

data_path = "data/sensor_data.csv"

loader = DataLoader(data_path)

df = loader.load_data()

features = loader.get_sensor_features(df)

print("Dataset Loaded Successfully\n")

print("First 5 rows:")
print(features.head())