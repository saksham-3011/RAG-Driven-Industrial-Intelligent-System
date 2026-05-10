from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import os


class VectorStoreManager:

    def __init__(self):

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vector_store = None
        self.db_path = "vector_db"   # folder to store FAISS index

    def create_or_load_vector_store(self, documents):

        """
        Create FAISS DB (first time) OR load existing one
        """

        if os.path.exists(self.db_path):

            print("[INFO] Loading existing vector database...")

            self.vector_store = FAISS.load_local(
                self.db_path,
                self.embedding_model,
                allow_dangerous_deserialization=True
            )

        else:
            print("[INFO] Creating vector database (first time only)...")

            self.vector_store = FAISS.from_documents(
                documents,
                self.embedding_model
            )

            self.vector_store.save_local(self.db_path)

        return self.vector_store

    def add_documents(self, chunks):
        """
        Add new document chunks to the existing FAISS index and save
        """

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embedding_model)
        else:
            self.vector_store.add_documents(chunks)

        self.vector_store.save_local(self.db_path)

    def similarity_search(self, query, k=3):

        return self.vector_store.similarity_search(query, k=k)