import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:

    def __init__(self, documents_path):

        self.documents_path = documents_path

        # text splitter for chunking documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

    def load_documents(self):
        """
        Load all PDF documents from the documents folder
        """

        documents = []

        for file in os.listdir(self.documents_path):

            if file.endswith(".pdf"):

                file_path = os.path.join(self.documents_path, file)

                loader = PyPDFLoader(file_path)

                docs = loader.load()

                documents.extend(docs)

        return documents

    def split_documents(self, documents):
        """
        Split documents into smaller chunks
        """

        chunks = self.text_splitter.split_documents(documents)

        return chunks