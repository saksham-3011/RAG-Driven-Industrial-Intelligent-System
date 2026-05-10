import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from predictive_module.predictive_engine import PredictiveMaintenanceEngine
from rag_module.document_loader import DocumentLoader
from rag_module.vector_store import VectorStoreManager
from rag_module.rag_engine import RAGEngine
from router.query_router import QueryRouter


# --- Setup Predictive Engine ---
predictive_engine = PredictiveMaintenanceEngine("data/sensor_data.csv")


# --- Setup RAG Engine ---
documents_path = "data/documents"

loader = DocumentLoader(documents_path)
documents = loader.load_documents()
chunks = loader.split_documents(documents)

vector_manager = VectorStoreManager()
vector_store = vector_manager.create_vector_store(chunks)

rag_engine = RAGEngine(vector_manager, model="tinyllama")


# --- Router ---
router = QueryRouter(predictive_engine, rag_engine)


# --- Test Queries ---
queries = [
    "Is the machine behaving abnormally?",
    "What causes high torque in machines?"
]

for q in queries:

    print(f"\nUser Query: {q}\n")

    response = router.route(q)

    print(response)
    print("=" * 60)