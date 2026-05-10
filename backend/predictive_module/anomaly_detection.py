from sklearn.ensemble import IsolationForest


class AnomalyDetector:

    def __init__(self, contamination=0.05):
        """
        contamination = expected percentage of anomalies
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42
        )

    def train(self, X):
        """
        Train Isolation Forest on sensor data
        """
        self.model.fit(X)

    def detect(self, X):
        """
        Detect anomalies

        Returns:
        1  -> normal
        -1 -> anomaly
        """
        predictions = self.model.predict(X)
        return predictions

    def anomaly_scores(self, X):
        """
        Return anomaly scores
        """
        scores = self.model.decision_function(X)
        return scores