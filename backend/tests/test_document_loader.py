import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag_module.document_loader import DocumentLoader


documents_path = "data/documents"

loader = DocumentLoader(documents_path)

documents = loader.load_documents()

chunks = loader.split_documents(documents)

print("Documents loaded:", len(documents))

print("Chunks created:", len(chunks))

print("\nExample chunk:\n")

print(chunks[0].page_content)