from predictive_module.data_loader import DataLoader
from predictive_module.anomaly_detection import AnomalyDetector

data_path = "data/sensor_data.csv"

loader = DataLoader(data_path)

df = loader.load_data()

features = loader.get_sensor_features(df)

detector = AnomalyDetector()

detector.train(features)

predictions = detector.detect(features)

print("Total samples:", len(predictions))

print("Anomalies detected:", sum(predictions == -1))

print("Normal points:", sum(predictions == 1))