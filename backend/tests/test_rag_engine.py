import sys
import os

# allow imports from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag_module.document_loader import DocumentLoader
from rag_module.vector_store import VectorStoreManager
from rag_module.rag_engine import RAGEngine


documents_path = "data/documents"
# load documents
loader = DocumentLoader(documents_path)
documents = loader.load_documents()

# split into chunks
chunks = loader.split_documents(documents)

# create vector database
vector_manager = VectorStoreManager()
vector_store = vector_manager.create_vector_store(chunks)

# initialize RAG engine
rag = RAGEngine(vector_manager, model="tinyllama")

query = "Why does high torque occur in machines?"

response = rag.query(query)

print("\nAI Response:\n")
print(response)