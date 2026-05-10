class QueryRouter:

    def __init__(self, predictive_engine, rag_engine):
        self.predictive_engine = predictive_engine
        self.rag_engine = rag_engine

    def route(self, query):

        query_lower = query.lower()

        # -------- RAG KEYWORDS (PRIORITY) --------
        rag_keywords = [
            "why",
            "cause",
            "reason",
            "how",
            "what causes",
            "explain",
            "prevent",
            "maintenance",
            "failure"
        ]

        # -------- PREDICTIVE KEYWORDS --------
        predictive_keywords = [
            "anomaly",
            "abnormal",
            "status",
            "health",
            "condition",
            "rate",
            "report",
            "summary"
        ]

        # -------- ROUTING LOGIC --------

        # RAG FIRST (IMPORTANT)
        if any(word in query_lower for word in rag_keywords):
            result = self.rag_engine.query(query)
            return f"Knowledge-Based Answer:\n\n{result}"

        # Predictive
        elif any(word in query_lower for word in predictive_keywords):
            result = self.predictive_engine.answer_query(query)
            return f"Predictive Maintenance Result:\n\n{result}"

        # Default → RAG
        else:
            result = self.rag_engine.query(query)
            return f"Knowledge-Based Answer:\n\n{result}"