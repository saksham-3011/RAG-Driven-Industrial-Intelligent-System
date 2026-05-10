# RAG-Driven Industrial Intelligence System

An AI-powered industrial maintenance platform that combines:

- Predictive Maintenance using Machine Learning
- Retrieval-Augmented Generation (RAG)
- Intelligent Query Routing
- Real-time anomaly analysis
- Technical knowledge retrieval using local LLMs

The system enables industrial operators to monitor machine health, detect abnormal behavior, and retrieve maintenance insights from technical documentation through a unified conversational interface.

---

# Overview

Modern industrial environments generate large volumes of sensor data while also relying on extensive technical documentation for diagnostics and maintenance. Traditional systems often separate machine monitoring from technical reasoning, making fault diagnosis slow and inefficient.

This project bridges that gap by integrating:

- Data-driven anomaly detection
- Knowledge-based reasoning
- Semantic document retrieval
- Natural language interaction

The system supports both structured sensor data and unstructured maintenance manuals within a single intelligent pipeline.

---

# Key Features

## Predictive Maintenance Engine
- Isolation Forest based anomaly detection
- Real-time machine health monitoring
- Automatic anomaly rate calculation
- Machine risk classification
- Fast retraining using uploaded sensor data
- CSV-based sensor ingestion

## Retrieval-Augmented Generation (RAG)
- PDF document ingestion
- Intelligent document chunking
- Semantic vector search using FAISS
- Context-aware response generation
- Technical knowledge retrieval
- Local LLM inference using TinyLlama + Ollama

## Intelligent Query Routing
The system automatically determines whether a query should be processed by:

- Predictive analytics pipeline
- Knowledge retrieval pipeline

This enables efficient handling of both analytical and diagnostic queries.

## REST API Architecture
- FastAPI-powered backend
- Modular processing pipelines
- Structured JSON responses
- Dedicated upload and chat endpoints

---

# System Architecture

```text
                        ┌────────────────────┐
                        │   User Interface   │
                        └─────────┬──────────┘
                                  │
                                  ▼
                        ┌────────────────────┐
                        │   FastAPI Backend  │
                        └─────────┬──────────┘
                                  │
                         ┌────────┴────────┐
                         ▼                 ▼
                ┌────────────────┐  ┌────────────────┐
                │ Predictive ML  │  │   RAG Engine   │
                │    Module      │  │ (FAISS + LLM)  │
                └────────────────┘  └────────────────┘
                         │                 │
                         ▼                 ▼
               Machine Health       Knowledge-Based
                    Analysis            Responses
```

---

# Technology Stack

## Backend
- FastAPI
- Python
- scikit-learn
- pandas
- LangChain
- FAISS
- HuggingFace Transformers
- Ollama

## Machine Learning
- Isolation Forest
- Unsupervised anomaly detection

## RAG Pipeline
- Sentence Transformers
- FAISS vector database
- Recursive text chunking
- TinyLlama

## Frontend
- React
- Vite
- CSS

---

# Core Functionalities

## 1. Predictive Maintenance Pipeline

The predictive engine analyzes industrial sensor data to identify abnormal machine behavior.

### Input Parameters
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

### Workflow

```text
CSV Upload
    ↓
Data Validation
    ↓
Feature Extraction
    ↓
Isolation Forest Model
    ↓
Anomaly Detection
    ↓
Health Status Generation
```

### Output
- Anomaly percentage
- Machine health status
- Risk classification
- Maintenance alerts

---

## 2. RAG-Based Knowledge Retrieval

The RAG engine processes industrial manuals and generates context-aware answers.

### Workflow

```text
PDF Upload
    ↓
Text Extraction
    ↓
Chunking
    ↓
Embedding Generation
    ↓
FAISS Vector Storage
    ↓
Similarity Search
    ↓
TinyLlama Response Generation
```

### Features
- Context-aware answers
- Technical troubleshooting support
- Retrieval-based reasoning
- Local inference without cloud dependency

---

# Query Routing Mechanism

The routing engine intelligently classifies user queries.

### Predictive Queries
Examples:
- "Is the machine behaving abnormally?"
- "What is the current machine health status?"

### Knowledge-Based Queries
Examples:
- "What causes high torque in machines?"
- "How can machine failures be prevented?"

---

# Dataset

The system uses industrial sensor datasets containing:

- Temperature readings
- Rotational speed
- Torque values
- Tool wear metrics

The anomaly detection model is trained using unsupervised learning techniques, making it suitable even when labeled failure data is unavailable.

---

# API Endpoints

## Chat Endpoint

```http
POST /api/chat
```

### Example Request

```json
{
  "message": "What causes abnormal temperature increase in machines?"
}
```

---

## Upload Sensor Data

```http
POST /api/upload/csv
```

Uploads machine sensor datasets and retrains the anomaly detection model.

---

## Upload Technical Documents

```http
POST /api/upload/pdf
```

Uploads technical manuals and updates the vector knowledge base.

---

# Project Structure

```text
backend/
│
├── predictive_module/
│   ├── anomaly_detection.py
│   ├── predictive_engine.py
│   └── data_loader.py
│
├── rag_module/
│   ├── document_loader.py
│   ├── vector_store.py
│   └── response_generator.py
│
├── router/
│   └── query_router.py
│
├── data/
│   ├── sensor_data.csv
│   └── documents/
│
├── vector_db/
│
└── main.py

frontend/
│
├── src/
├── public/
└── package.json
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/RAG-Driven-Industrial-Intelligence-System.git
cd RAG-Driven-Industrial-Intelligence-System
```

---

## Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

#### Windows

```bash
.venv\Scripts\activate
```

#### Linux / macOS

```bash
source .venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Backend

```bash
cd backend
uvicorn main:app --reload
```

Backend runs on:

```text
http://localhost:8000
```

---

# Running the Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on:

```text
http://localhost:5173
```

---

# Running Ollama

Install Ollama and pull TinyLlama:

```bash
ollama pull tinyllama
```

Start Ollama before launching the backend.

---

# Performance Metrics

| Metric | Performance |
|---|---|
| Predictive Query Response | < 0.05 sec |
| RAG Query Response | 2 – 5 sec |
| CSV Retraining Time | 0.1 – 0.5 sec |
| FAISS Search Time | < 10 ms |
| System Throughput | 10 – 30 req/min |

---

# Sample Queries

## Predictive Queries
- Is the machine behaving abnormally?
- Give me a summary report of machine condition
- What is the current machine health status?

## Knowledge-Based Queries
- What causes high torque in machines?
- Explain abnormal temperature increase
- How can machine failures be prevented?

---

# Future Improvements

- Real-time streaming sensor analysis
- Advanced intent classification
- Multi-model anomaly detection
- Dashboard visualization
- Conversation memory
- Asynchronous response generation
- Support for larger LLMs
- Multi-user authentication
- Cloud deployment support

---

# Advantages of the System

- Unified predictive + retrieval architecture
- Fully local deployment
- No dependency on external cloud APIs
- Modular and scalable design
- Fast anomaly analysis
- Context-aware industrial diagnostics
- Supports both structured and unstructured data
