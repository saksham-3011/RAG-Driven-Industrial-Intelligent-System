import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag_module.document_loader import DocumentLoader
from rag_module.vector_store import VectorStoreManager


documents_path = "data/documents"

loader = DocumentLoader(documents_path)

documents = loader.load_documents()

chunks = loader.split_documents(documents)

vector_manager = VectorStoreManager()

vector_store = vector_manager.create_vector_store(chunks)

query = "What causes high torque in machines?"

results = vector_manager.similarity_search(query)

print("\nTop retrieved chunks:\n")

for r in results:
    print(r.page_content[:500])
    print("\n---\n")