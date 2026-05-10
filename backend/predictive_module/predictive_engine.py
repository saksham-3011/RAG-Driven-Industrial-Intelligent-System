from predictive_module.data_loader import DataLoader
from predictive_module.anomaly_detection import AnomalyDetector


class PredictiveMaintenanceEngine:

    def __init__(self, data_path):

        loader = DataLoader(data_path)
        df = loader.load_data()

        # numeric features only
        self.data = loader.get_sensor_features(df)

        self.detector = AnomalyDetector()

        # train once
        self.detector.train(self.data)

        # store predictions once
        self.predictions = self.detector.detect(self.data)

    def reload(self, data_path):
        """
        Reload data and retrain the model with new sensor data
        """

        loader = DataLoader(data_path)
        df = loader.load_data()
        self.data = loader.get_sensor_features(df)
        self.detector = AnomalyDetector()
        self.detector.train(self.data)
        self.predictions = self.detector.detect(self.data)

    # ---------------- CORE ANALYSIS ----------------
    def run_analysis(self):

        total = len(self.predictions)
        anomalies = sum(self.predictions == -1)
        normal = total - anomalies

        return {
            "total_samples": total,
            "normal_machines": normal,
            "anomalies_detected": anomalies
        }

    # ---------------- REPORT ----------------
    def generate_report(self):

        result = self.run_analysis()

        anomaly_rate = result["anomalies_detected"] / result["total_samples"]

        report = f"""
        Predictive Maintenance Report

        Total Machines Analysed: {result['total_samples']}
        Normal Machines: {result['normal_machines']}
        Anomalies Detected: {result['anomalies_detected']}

        Anomaly Rate: {anomaly_rate:.2%}
        """

        if anomaly_rate <= 0.02:
            report += "Machine operation appears normal.\n"

        elif anomaly_rate <= 0.05:
            report += "Minor anomalies detected. Monitoring recommended.\n"

        else:
            report += "Significant abnormal machine behaviour detected.\n"

        return report

    # ---------------- QUERY HANDLING ----------------
    def answer_query(self, query):

        query = query.lower()

        total = len(self.predictions)
        anomalies = sum(self.predictions == -1)
        normal = total - anomalies
        anomaly_rate = anomalies / total

        if "rate" in query:
            return f"Anomaly Rate: {anomaly_rate:.2%}"

        elif "summary" in query:
        
            if anomaly_rate < 0.02:
                condition = "The system is operating under normal conditions with very few anomalies."
                future = "No immediate risks are expected, and the system is likely to remain stable."

            elif anomaly_rate < 0.05:
                condition = "The system is mostly stable but shows minor anomalies."
                future = "If not monitored, these minor issues could develop into faults over time."

            else:
                condition = "The system is experiencing significant abnormal behavior."
                future = "There is a high risk of failure in the near future if corrective actions are not taken."

            return (
                f"Machine Condition Summary:\n\n"
                f"The system has analyzed {total} machines, out of which {anomalies} show abnormal behavior.\n\n"
                f"Current Status:\n{condition}\n\n"
                f"Performance Insight:\nThe anomaly rate is {anomaly_rate:.2%}, indicating overall system health.\n\n"
                f"Future Outlook:\n{future}"
            )

        elif "health" in query or "condition" in query:
            if anomaly_rate < 0.02:
                status = "Machine is operating normally."
            elif anomaly_rate < 0.05:
                status = "Minor anomalies detected. Monitoring recommended."
            else:
                status = "Significant abnormal behavior detected."

            return (
            f"Machine Health Status:\n\n"
            f"Current Condition:\n{status}\n\n"
            f"Anomaly Rate: {anomaly_rate:.2%}\n"
            f"This reflects the current operational stability of the system."
        )

        else:
            return self.generate_report()