import streamlit as st
import sys
import os
import pandas as pd

# fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from predictive_module.predictive_engine import PredictiveMaintenanceEngine
from rag_module.document_loader import DocumentLoader
from rag_module.vector_store import VectorStoreManager
from rag_module.rag_engine import RAGEngine
from router.query_router import QueryRouter
from langchain_community.document_loaders import PyPDFLoader


# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Industrial AI Assistant", layout="wide")

st.title("🔧 Industrial Maintenance AI Assistant")
st.write("Ask about machine health or maintenance knowledge.")


# ------------------ LOAD SYSTEM (SESSION STATE) ------------------
def load_system():

    # Predictive Engine
    predictive_engine = PredictiveMaintenanceEngine("data/sensor_data.csv")

    # RAG Setup
    documents_path = "data/documents"

    loader = DocumentLoader(documents_path)

    vector_manager = VectorStoreManager()

    # ONLY load documents if DB does NOT exist
    if not os.path.exists("vector_db"):

        loader = DocumentLoader(documents_path)
        documents = loader.load_documents()
        chunks = loader.split_documents(documents)

        vector_manager.create_or_load_vector_store(chunks)

    else:
        vector_manager.create_or_load_vector_store([])

    rag_engine = RAGEngine(vector_manager, model="tinyllama")

    # Router
    router = QueryRouter(predictive_engine, rag_engine)

    return predictive_engine, vector_manager, rag_engine, router


# use session state so engines can be updated after uploads
if "router" not in st.session_state:
    predictive_engine, vector_manager, rag_engine, router = load_system()
    st.session_state.predictive_engine = predictive_engine
    st.session_state.vector_manager = vector_manager
    st.session_state.rag_engine = rag_engine
    st.session_state.router = router

router = st.session_state.router


# ------------------ SIDEBAR: FILE UPLOADS ------------------
st.sidebar.header("📁 Upload Data")

# ---- PDF Upload ----
st.sidebar.subheader("📄 Upload Maintenance PDF")
uploaded_pdf = st.sidebar.file_uploader(
    "Add a PDF to the knowledge base",
    type="pdf",
    key="pdf_uploader"
)

if uploaded_pdf:

    save_path = os.path.join("data", "documents", uploaded_pdf.name)

    with open(save_path, "wb") as f:
        f.write(uploaded_pdf.getbuffer())

    # load and chunk the new PDF
    loader = DocumentLoader("data/documents")
    new_docs = PyPDFLoader(save_path).load()
    chunks = loader.split_documents(new_docs)

    # add to existing FAISS index
    st.session_state.vector_manager.add_documents(chunks)

    st.sidebar.success(f"✅ {uploaded_pdf.name} added to knowledge base!")


# ---- CSV Upload ----
st.sidebar.subheader("📊 Upload Sensor Data CSV")
uploaded_csv = st.sidebar.file_uploader(
    "Replace sensor data for predictive analysis",
    type="csv",
    key="csv_uploader"
)

if uploaded_csv:

    required_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    try:
        new_df = pd.read_csv(uploaded_csv)

        # validate required columns
        missing = [col for col in required_columns if col not in new_df.columns]

        if missing:
            st.sidebar.error(
                f"❌ CSV is missing required columns:\n\n"
                + "\n".join(f"- {col}" for col in missing)
            )

        else:
            save_path = "data/sensor_data.csv"
            new_df.to_csv(save_path, index=False)

            # retrain the predictive engine
            st.session_state.predictive_engine.reload(save_path)

            st.sidebar.success(
                f"✅ Sensor data updated! "
                f"({len(new_df)} rows loaded, model retrained)"
            )

    except Exception as e:
        st.sidebar.error(f"❌ Error reading CSV: {e}")


# ------------------ CHAT HISTORY ------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ------------------ USER INPUT ------------------
user_input = st.chat_input("Ask your question...")

if user_input:

    # show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = router.route(user_input)

            st.markdown(response)

    # store response
    st.session_state.messages.append({"role": "assistant", "content": response})