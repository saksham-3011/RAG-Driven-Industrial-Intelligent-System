import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from predictive_module.predictive_engine import PredictiveMaintenanceEngine

data_path = "data/sensor_data.csv"

engine = PredictiveMaintenanceEngine(data_path)

report = engine.generate_report()

print(report)