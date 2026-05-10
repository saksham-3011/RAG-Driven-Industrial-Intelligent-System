import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd

from predictive_module.predictive_engine import PredictiveMaintenanceEngine
from rag_module.document_loader import DocumentLoader
from rag_module.vector_store import VectorStoreManager
from rag_module.rag_engine import RAGEngine
from router.query_router import QueryRouter
from langchain_community.document_loaders import PyPDFLoader


# ------------------ APP SETUP ------------------
app = FastAPI(
    title="Industrial Maintenance AI API",
    swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    openapi_tags=[
        {"name": "Chat Interface", "description": "Endpoints for chat and upload operations."}
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://localhost:5175"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Base directory (backend/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCUMENTS_DIR = os.path.join(DATA_DIR, "documents")
SENSOR_CSV = os.path.join(DATA_DIR, "sensor_data.csv")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")


# ------------------ LOAD SYSTEM ------------------
def load_system():
    predictive_engine = PredictiveMaintenanceEngine(SENSOR_CSV)

    loader = DocumentLoader(DOCUMENTS_DIR)
    vector_manager = VectorStoreManager()
    vector_manager.db_path = VECTOR_DB_DIR

    if not os.path.exists(VECTOR_DB_DIR):
        documents = loader.load_documents()
        chunks = loader.split_documents(documents)
        vector_manager.create_or_load_vector_store(chunks)
    else:
        vector_manager.create_or_load_vector_store([])

    rag_engine = RAGEngine(vector_manager, model="tinyllama")
    router = QueryRouter(predictive_engine, rag_engine)

    return predictive_engine, vector_manager, router


predictive_engine, vector_manager, router = load_system()


# ------------------ MODELS ------------------
class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


class UploadResponse(BaseModel):
    success: bool
    message: str


# ------------------ ENDPOINTS ------------------
@app.post("/api/chat", response_model=ChatResponse, tags=["Chat Interface"])
def chat(request: ChatRequest):
    result = router.route(request.message)
    return ChatResponse(response=result)


@app.post("/api/upload/pdf", response_model=UploadResponse, tags=["Chat Interface"])
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return UploadResponse(success=False, message="Only PDF files are accepted.")

    save_path = os.path.join(DOCUMENTS_DIR, file.filename)

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    loader = DocumentLoader(DOCUMENTS_DIR)
    new_docs = PyPDFLoader(save_path).load()
    chunks = loader.split_documents(new_docs)
    vector_manager.add_documents(chunks)

    return UploadResponse(
        success=True,
        message=f"{file.filename} added to knowledge base ({len(chunks)} chunks indexed)."
    )


@app.post("/api/upload/csv", response_model=UploadResponse, tags=["Chat Interface"])
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        return UploadResponse(success=False, message="Only CSV files are accepted.")

    required_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    try:
        import io
        content = await file.read()
        
        # Read directly into pandas to validate
        new_df = pd.read_csv(io.BytesIO(content))
        missing = [col for col in required_columns if col not in new_df.columns]

        if missing:
            return UploadResponse(
                success=False,
                message=f"CSV is missing required columns: {', '.join(missing)}"
            )

        # If valid, write directly to SENSOR_CSV (avoids os.replace permission errors on Windows)
        new_df.to_csv(SENSOR_CSV, index=False)
        
        # Retrain the predictive engine
        predictive_engine.reload(SENSOR_CSV)

        return UploadResponse(
            success=True,
            message=f"Sensor data updated ({len(new_df)} rows). Model retrained."
        )

    except Exception as e:
        return UploadResponse(success=False, message=f"Error processing CSV: {str(e)}")
