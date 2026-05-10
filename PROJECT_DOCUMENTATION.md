# Industrial Maintenance AI — Complete Project Documentation

---

## Table of Contents

1. [System Overview and Objective](#1-system-overview-and-objective)
2. [Complete Folder Structure](#2-complete-folder-structure)
3. [Code Architecture and Component Map](#3-code-architecture-and-component-map)
4. [End-to-End Data Flow](#4-end-to-end-data-flow)
5. [Backend — FastAPI Orchestration Layer](#5-backend--fastapi-orchestration-layer)
6. [Predictive Maintenance Engine — ML Pipeline](#6-predictive-maintenance-engine--ml-pipeline)
7. [RAG Engine — Retrieval-Augmented Generation Pipeline](#7-rag-engine--retrieval-augmented-generation-pipeline)
8. [Query Router — Intent Detection and Dispatch](#8-query-router--intent-detection-and-dispatch)
9. [Frontend — React + Vite User Interface](#9-frontend--react--vite-user-interface)
10. [Streamlit Interface (Legacy/Alternative)](#10-streamlit-interface-legacyalternative)
11. [API Reference — All Endpoints](#11-api-reference--all-endpoints)
12. [Test Suite](#12-test-suite)
13. [Technology Stack and Dependencies](#13-technology-stack-and-dependencies)
14. [How to Run the Project](#14-how-to-run-the-project)
15. [System Strengths](#15-system-strengths)
16. [System Limitations](#16-system-limitations)
17. [Potential Improvements](#17-potential-improvements)

---

## 1. System Overview and Objective

This project implements an **Industrial Maintenance AI Assistant** — a full-stack application that combines two fundamentally different artificial intelligence paradigms into a single conversational interface. The first paradigm is a **Predictive Maintenance Engine** that uses unsupervised machine learning to detect anomalous behavior in industrial sensor data. The second paradigm is a **Retrieval-Augmented Generation (RAG) Engine** that ingests technical maintenance manuals in PDF format, stores them as vector embeddings in a local FAISS database, and uses a locally-hosted Large Language Model (TinyLlama via Ollama) to answer diagnostic questions grounded exclusively in the uploaded documentation.

The fundamental problem being solved is the cognitive overhead placed upon human operators in industrial environments. These operators must simultaneously monitor numerical sensor streams for signs of mechanical degradation and cross-reference hundreds of pages of dense technical manuals to understand root causes and corrective actions. This system unifies both of those workflows behind a single chat interface. An operator types a natural language question, and an intelligent routing layer determines whether the question requires a statistical health analysis (routed to the Predictive Engine) or a knowledge-based diagnostic answer (routed to the RAG Engine), and then returns a structured, human-readable response.

The architecture is split into three major layers. The **backend** is a Python-based FastAPI server that hosts both AI engines, handles file uploads, manages the FAISS vector database, and exposes REST API endpoints. The **frontend** is a React application bundled with Vite that provides the conversational user interface. An **alternative Streamlit interface** also exists in the codebase as a standalone Python script. The backend communicates with the frontend over HTTP using JSON payloads and multipart form data, with CORS configured to allow the Vite development server on ports 5173–5175 to access the API running on port 8000.

---

## 2. Complete Folder Structure

```
interface_11/
│
├── app.py                          # Empty placeholder (unused)
├── README.md                       # Empty placeholder
├── requirements.txt                # Root-level Python dependencies (110 packages)
│
├── backend/                        # ★ PRIMARY BACKEND — FastAPI server
│   ├── main.py                     # FastAPI application entry point with all API endpoints
│   ├── requirements.txt            # Backend-specific Python dependencies (114 packages)
│   │
│   ├── predictive_module/          # Machine Learning anomaly detection subsystem
│   │   ├── data_loader.py          # Loads and preprocesses CSV sensor data via pandas
│   │   ├── anomaly_detection.py    # Isolation Forest model (train, detect, score)
│   │   └── predictive_engine.py    # Orchestrates ML pipeline: load → train → predict → report
│   │
│   ├── rag_module/                 # Retrieval-Augmented Generation subsystem
│   │   ├── document_loader.py      # PDF ingestion and recursive text chunking
│   │   ├── vector_store.py         # FAISS vector database management with HuggingFace embeddings
│   │   └── rag_engine.py           # LLM query execution via Ollama with context injection
│   │
│   ├── router/                     # Query routing and intent classification
│   │   └── query_router.py         # Keyword-based intent detection and engine dispatch
│   │
│   ├── data/                       # Data storage directory
│   │   ├── sensor_data.csv         # AI4I Predictive Maintenance dataset (~524 KB, 10,000 rows)
│   │   ├── documents/              # PDF knowledge base for RAG
│   │   │   ├── industrial_temperature_monitoring_guide.pdf
│   │   │   ├── industrial_torque_diagnostics_handbook.pdf
│   │   │   ├── nasa_systems_engineering_handbook.pdf         (~3.7 MB)
│   │   │   └── skf_bearing_maintenance_handbook.pdf          (~14.2 MB)
│   │   └── new_docs/               # Empty staging directory for future documents
│   │
│   ├── vector_db/                  # Persisted FAISS index files (auto-generated on first run)
│   │
│   ├── utils/                      # Utility modules
│   │   ├── config.py               # Empty placeholder for future configuration
│   │   └── helpers.py              # Empty placeholder for future helper functions
│   │
│   └── tests/                      # Test scripts for each subsystem
│       ├── test_loader.py          # Tests DataLoader CSV loading and feature extraction
│       ├── test_anomaly.py         # Tests AnomalyDetector training and prediction
│       ├── test_predictive_engine.py  # Tests PredictiveMaintenanceEngine report generation
│       ├── test_document_loader.py # Tests DocumentLoader PDF loading and chunking
│       ├── test_vector_store.py    # Tests VectorStoreManager vector creation and similarity search
│       ├── test_rag_engine.py      # Tests full RAG pipeline (load → chunk → embed → query LLM)
│       └── test_router.py          # Tests QueryRouter with both predictive and RAG queries
│
├── frontend/                       # ★ REACT + VITE FRONTEND
│   ├── index.html                  # HTML entry point with <div id="root">
│   ├── package.json                # Node.js dependencies (React 19, Vite 8)
│   ├── package-lock.json           # Locked dependency tree
│   ├── vite.config.js              # Vite bundler configuration with React plugin
│   ├── eslint.config.js            # ESLint configuration for React
│   ├── .gitignore                  # Git ignore rules for node_modules, dist, etc.
│   ├── README.md                   # Vite scaffolding README
│   ├── public/                     # Static public assets
│   ├── node_modules/               # Installed Node.js packages
│   └── src/                        # React source code
│       ├── main.jsx                # React DOM entry point (renders <App /> in StrictMode)
│       ├── index.css               # Global styles: Inter font, dark theme, scrollbar
│       ├── App.jsx                 # Main application component with chat, uploads, routing
│       ├── App.css                 # Full UI styling: sidebar, messages, animations, inputs
│       └── assets/                 # Static image assets
│
├── interface/                      # ★ STREAMLIT ALTERNATIVE INTERFACE
│   └── chat_interface.py           # Standalone Streamlit chatbot with same backend logic
│
└── data/                           # Root-level data directory
    └── New folder/                 # Empty placeholder
```

---

## 3. Code Architecture and Component Map

The system follows a modular, layered architecture. Each component has a single responsibility and communicates with other components through well-defined Python class interfaces. The diagram below illustrates how every component connects:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           FRONTEND (React + Vite)                           │
│                                                                              │
│   ┌───────────────────┐  ┌─────────────────┐  ┌─────────────────────────┐   │
│   │   Chat Interface  │  │  PDF Uploader   │  │    CSV Uploader         │   │
│   │  (sends POST to   │  │ (sends multipart│  │  (sends multipart       │   │
│   │   /api/chat)       │  │  to /api/upload │  │   to /api/upload/csv)   │   │
│   │                   │  │  /pdf)           │  │                         │   │
│   └────────┬──────────┘  └────────┬────────┘  └───────────┬─────────────┘   │
│            │                      │                        │                 │
└────────────┼──────────────────────┼────────────────────────┼─────────────────┘
             │ HTTP POST            │ HTTP POST              │ HTTP POST
             ▼                      ▼                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        BACKEND (FastAPI — main.py)                           │
│                                                                              │
│   ┌───────────────────────────────────────────────────────────────────────┐  │
│   │                        CORSMiddleware                                 │  │
│   │              (allows localhost:5173, 5174, 5175)                       │  │
│   └───────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│   ┌──────────────────┐     ┌──────────────────┐    ┌──────────────────────┐  │
│   │  POST /api/chat  │     │ POST /api/upload │    │ POST /api/upload/csv │  │
│   │                  │     │     /pdf          │    │                      │  │
│   └────────┬─────────┘     └────────┬─────────┘    └──────────┬───────────┘  │
│            │                        │                          │              │
│            ▼                        ▼                          ▼              │
│   ┌────────────────┐      ┌────────────────┐       ┌─────────────────────┐   │
│   │  QueryRouter   │      │ DocumentLoader │       │   DataLoader        │   │
│   │ (query_router  │      │ + VectorStore  │       │ + AnomalyDetector   │   │
│   │  .py)          │      │  Manager       │       │ + PredictiveEngine  │   │
│   └──┬──────────┬──┘      └────────────────┘       │   .reload()         │   │
│      │          │                                   └─────────────────────┘   │
│      │          │                                                            │
│      ▼          ▼                                                            │
│  ┌────────┐  ┌──────────┐                                                    │
│  │Predict-│  │   RAG    │                                                    │
│  │ive     │  │  Engine  │                                                    │
│  │Engine  │  │          │                                                    │
│  └────┬───┘  └────┬─────┘                                                    │
│       │           │                                                          │
│       ▼           ▼                                                          │
│  ┌─────────┐  ┌──────────────┐   ┌──────────────────────────────────────┐    │
│  │Isolation│  │FAISS Vector  │   │  Ollama (TinyLlama)                  │    │
│  │ Forest  │  │  Database    │──▶│  Local LLM for answer generation     │    │
│  │(sklearn)│  │(HuggingFace  │   │  (context-grounded responses)        │    │
│  └─────────┘  │ Embeddings)  │   └──────────────────────────────────────┘    │
│               └──────────────┘                                               │
└──────────────────────────────────────────────────────────────────────────────┘
```

The critical design principle is that the **QueryRouter** sits at the center of the system. Every user message passes through it. The router inspects the keywords in the message and dispatches the request to exactly one of the two engines. The Predictive Engine operates entirely on numerical data from the CSV file. The RAG Engine operates entirely on textual data from PDF documents. Neither engine is aware of the other; the router is the only component that holds references to both.

---

## 4. End-to-End Data Flow

This section traces the complete lifecycle of data through the system for each of the three primary operations: asking a chat question, uploading a PDF document, and uploading a CSV sensor file.

### 4.1 Chat Query Flow

When a user types a question into the frontend chat input and presses the send button, the React component constructs a JSON payload containing the message and sends an HTTP POST request to the backend at the endpoint `/api/chat`. The FastAPI server receives this payload, validates it against the `ChatRequest` Pydantic model (which requires a single string field named `message`), and passes the raw message string to the `QueryRouter.route()` method.

Inside the router, the message is converted to lowercase and scanned against two separate arrays of keywords. The first array contains RAG-oriented keywords: "why", "cause", "reason", "how", "what causes", "explain", "prevent", "maintenance", and "failure". The second array contains predictive-oriented keywords: "anomaly", "abnormal", "status", "health", "condition", "rate", "report", and "summary". The router checks the RAG keywords first, giving them priority. If any RAG keyword is found in the message, the query is forwarded to the RAG Engine. If no RAG keyword matches but a predictive keyword is found, the query goes to the Predictive Engine. If no keywords from either list match, the query defaults to the RAG Engine.

If routed to the **Predictive Engine**, the `answer_query()` method examines the query string for sub-keywords like "rate", "summary", "health", or "condition" and returns a formatted text response containing the anomaly rate, a machine condition summary, or a full maintenance report. The numerical data powering these responses comes from the Isolation Forest predictions that were computed at server startup.

If routed to the **RAG Engine**, the `query()` method performs a FAISS similarity search against the vector database, retrieving the top 3 most relevant text chunks from the indexed PDF documents. These chunks are concatenated into a context string (capped at 1500 characters, further trimmed to 900 characters in the prompt), injected into a system prompt instructing the LLM to answer solely from the context, and sent to the locally running TinyLlama model via the Ollama API. The LLM response is cleaned by stripping lines containing filler phrases like "sure", "question:", "here", or "according", and the cleaned output is returned.

The router wraps the engine output with a prefix label — either "Knowledge-Based Answer:" or "Predictive Maintenance Result:" — and returns it to the FastAPI endpoint, which wraps it in a `ChatResponse` Pydantic model and sends it back to the frontend as JSON. The React component receives the response and appends it to the chat message list, rendering it as an AI assistant bubble in the conversation.

### 4.2 PDF Upload Flow

When the user selects a PDF file through the sidebar upload component, the React frontend constructs a `FormData` object, appends the file, and sends an HTTP POST request to `/api/upload/pdf`. On the backend, FastAPI receives the file as an `UploadFile` object. The endpoint first validates that the filename ends with `.pdf`, rejecting non-PDF files with an error response. If valid, the raw bytes of the file are read asynchronously and written to the `backend/data/documents/` directory using the original filename.

Once the file is saved to disk, a new `DocumentLoader` instance is created pointing at the documents directory. The saved PDF is loaded using LangChain's `PyPDFLoader`, which extracts text page-by-page from the PDF. The extracted pages are then passed to the `split_documents()` method, which uses LangChain's `RecursiveCharacterTextSplitter` configured with a chunk size of 500 characters and a chunk overlap of 100 characters. This splits the text into small, overlapping segments.

These text chunks are then passed to `vector_manager.add_documents()`, which converts each chunk into a 384-dimensional embedding vector using the HuggingFace `sentence-transformers/all-MiniLM-L6-v2` model, adds them to the in-memory FAISS index, and saves the updated index back to the `backend/vector_db/` directory on disk. The endpoint responds with a success message indicating the filename and the number of chunks indexed.

### 4.3 CSV Upload Flow

When the user uploads a CSV file through the sidebar, the frontend sends it as multipart form data to `/api/upload/csv`. The FastAPI endpoint validates the file extension, reads the entire file content into memory, and uses `pandas.read_csv()` to parse the bytes into a DataFrame. The endpoint then performs schema validation by checking that the DataFrame contains all five required columns: "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", and "Tool wear [min]". If any required column is missing, the endpoint returns an error listing the missing columns.

If the schema is valid, the entire contents of the new DataFrame are written directly to `backend/data/sensor_data.csv`, overwriting the previous data entirely. The endpoint then calls `predictive_engine.reload(SENSOR_CSV)`, which triggers a full re-execution of the ML pipeline: the new CSV is loaded by the `DataLoader`, the non-sensor columns ("UDI", "Product ID") are dropped, the five sensor feature columns are extracted and coerced to numeric types, and a brand-new `IsolationForest` model is instantiated, trained on the new data, and used to generate fresh predictions — all in-memory, without needing to restart the server. The endpoint responds with a success message indicating the number of rows loaded and confirming that the model has been retrained.

---

## 5. Backend — FastAPI Orchestration Layer

The backend is implemented in a single file, `backend/main.py`, which serves as the centralized orchestration layer for the entire system. It is built on **FastAPI**, a modern, high-performance Python web framework that provides automatic OpenAPI documentation, type validation via Pydantic models, and native support for asynchronous request handling.

### 5.1 Application Initialization

When the server starts (via `uvicorn main:app --reload`), the following initialization sequence executes synchronously before the server begins accepting requests:

**Step 1 — CORS Configuration.** The FastAPI app is created and configured with `CORSMiddleware` to allow cross-origin requests from three specific origins: `http://localhost:5173`, `http://localhost:5174`, and `http://localhost:5175`. These correspond to the ports that the Vite development server may use. All HTTP methods and headers are permitted, and credentials (cookies, authorization headers) are allowed. This is mandatory because the frontend and backend run on separate ports during development, and browsers block cross-origin requests by default.

**Step 2 — Path Resolution.** The server computes absolute paths for four critical directories and files: `BASE_DIR` (the `backend/` folder itself), `DATA_DIR` (the `backend/data/` folder), `DOCUMENTS_DIR` (the `backend/data/documents/` folder where PDFs are stored), `SENSOR_CSV` (the full path to `backend/data/sensor_data.csv`), and `VECTOR_DB_DIR` (the path to the `backend/vector_db/` folder where the FAISS index is persisted).

**Step 3 — System Loading.** The `load_system()` function initializes all three major subsystems. First, it creates a `PredictiveMaintenanceEngine` instance, which immediately loads the CSV, extracts sensor features, trains an Isolation Forest, and runs predictions on the entire dataset. Second, it creates a `DocumentLoader` and a `VectorStoreManager`. If the `vector_db/` directory does not yet exist (first run), it loads all PDFs from the documents directory, splits them into chunks, creates embeddings, builds a new FAISS index, and saves it to disk. If the directory already exists (subsequent runs), it loads the existing FAISS index from disk, skipping the expensive embedding computation. Third, it creates a `RAGEngine` configured to use TinyLlama via Ollama, and a `QueryRouter` that holds references to both the Predictive Engine and the RAG Engine. These three objects — `predictive_engine`, `vector_manager`, and `router` — are stored as module-level globals and reused for all subsequent requests.

### 5.2 Pydantic Request and Response Models

The backend defines three Pydantic models for request/response validation:

**`ChatRequest`** — Contains a single field `message` of type `str`. This represents the user's natural language question sent from the chat input.

**`ChatResponse`** — Contains a single field `response` of type `str`. This wraps the AI-generated answer that is sent back to the frontend.

**`UploadResponse`** — Contains two fields: `success` (boolean) and `message` (string). This is used by both the PDF and CSV upload endpoints to communicate success or failure along with a descriptive message.

### 5.3 Endpoint Details

The backend exposes three endpoints. Their full specifications are documented in [Section 11 — API Reference](#11-api-reference--all-endpoints).

---

## 6. Predictive Maintenance Engine — ML Pipeline

The Predictive Maintenance Engine is responsible for all quantitative, statistical analysis of machine sensor data. It is composed of three Python classes spread across two files within the `backend/predictive_module/` directory.

### 6.1 DataLoader (`data_loader.py`)

The `DataLoader` class is responsible for loading the raw CSV sensor data and extracting the specific numeric features required by the anomaly detection model.

**`__init__(self, data_path)`** — Stores the filesystem path to the CSV file.

**`load_data(self)`** — Validates that the CSV file exists on disk (raising a `FileNotFoundError` if not), reads it into a pandas DataFrame using `pd.read_csv()`, and drops two columns that are irrelevant to anomaly detection: "UDI" (a unique row identifier) and "Product ID" (a product serial number). The `errors="ignore"` parameter ensures the operation does not fail if these columns are already absent. The method returns the cleaned DataFrame.

**`get_sensor_features(self, df)`** — Extracts exactly five columns that represent the core sensor telemetry: "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", and "Tool wear [min]". These columns are coerced to numeric types using `pd.to_numeric(errors="coerce")`, converting any non-numeric values to `NaN`. Any rows containing `NaN` values are then dropped to prevent the ML model from encountering invalid input. The method returns a clean, purely numeric pandas DataFrame.

### 6.2 The AI4I Dataset

The sensor data used by this system is the **AI4I 2020 Predictive Maintenance Dataset**. The CSV file (`backend/data/sensor_data.csv`) contains approximately 10,000 rows, each representing a single machine observation. The complete column schema is:

| Column | Description |
|---|---|
| `UDI` | Unique identifier (1 to 10000) — dropped during preprocessing |
| `Product ID` | Product serial number with quality type prefix (L/M/H) — dropped during preprocessing |
| `Type` | Quality type: L (Low, 50%), M (Medium, 30%), H (High, 20%) — not used by ML model |
| `Air temperature [K]` | Ambient air temperature in Kelvin — **USED** |
| `Process temperature [K]` | Process temperature in Kelvin — **USED** |
| `Rotational speed [rpm]` | Spindle rotational speed in revolutions per minute — **USED** |
| `Torque [Nm]` | Torque applied in Newton-meters — **USED** |
| `Tool wear [min]` | Cumulative tool wear time in minutes — **USED** |
| `Machine failure` | Binary label (0/1) — not used by the unsupervised model |
| `TWF` | Tool Wear Failure flag — not used |
| `HDF` | Heat Dissipation Failure flag — not used |
| `PWF` | Power Failure flag — not used |
| `OSF` | Overstrain Failure flag — not used |
| `RNF` | Random Failure flag — not used |

Only the five numeric sensor columns (Air temperature, Process temperature, Rotational speed, Torque, Tool wear) are extracted and passed to the Isolation Forest. The binary failure labels exist in the dataset but are intentionally ignored because the system uses an unsupervised approach that does not require labeled training data.

### 6.3 AnomalyDetector (`anomaly_detection.py`)

The `AnomalyDetector` class wraps scikit-learn's `IsolationForest` algorithm and provides three methods:

**`__init__(self, contamination=0.05)`** — Creates an `IsolationForest` model with a contamination parameter of 0.05 (5%) and a fixed random_state of 42 for reproducibility. The contamination parameter tells the algorithm to assume that approximately 5% of the data points are anomalous. This is a critical design assumption: it forces the model to always flag the most extreme 5% of sensor readings as outliers.

**`train(self, X)`** — Calls `self.model.fit(X)`, which builds an ensemble of random isolation trees from the training data. Each tree in the forest works by randomly selecting a feature and randomly selecting a split value within that feature's range, then recursively partitioning the data. Data points that are structurally different from the majority require fewer random partitions to be isolated, meaning they end up on shorter paths from the root of the tree. The average path length across all trees in the forest becomes the anomaly score for each data point.

**`detect(self, X)`** — Calls `self.model.predict(X)`, which returns an array of labels where `1` indicates a normal observation and `-1` indicates an anomaly. The boundary between normal and anomalous is determined by the contamination threshold set during initialization.

**`anomaly_scores(self, X)`** — Calls `self.model.decision_function(X)`, which returns the raw anomaly score for each observation. Lower scores indicate more anomalous behavior. This method exists in the codebase but is not currently used by any endpoint or the predictive engine; it is available for future use such as visualizations or ranking.

### 6.4 Why Isolation Forest Is Suitable

Isolation Forest was chosen for this use case for several important reasons. First, it is an **unsupervised** algorithm, meaning it does not require labeled examples of machine failures to learn what "abnormal" looks like. In real industrial environments, failures are rare and often varied, making it impractical to collect a representative labeled dataset for every failure mode. Second, Isolation Forest is inherently suited to **high-dimensional numeric data** — the five sensor features span different physical scales (Kelvin, RPM, Newton-meters, minutes), and the tree-based random partitioning handles these heterogeneous scales gracefully without requiring feature normalization. Third, it is **computationally efficient**, scaling well to the 10,000-row dataset used here, with training completing in milliseconds.

### 6.5 PredictiveMaintenanceEngine (`predictive_engine.py`)

The `PredictiveMaintenanceEngine` class is the top-level orchestrator for the entire ML subsystem. It coordinates the data loader, the anomaly detector, and the human-readable interpretation logic.

**`__init__(self, data_path)`** — Instantiates a `DataLoader`, loads the CSV, extracts sensor features, creates an `AnomalyDetector`, trains it on the features, and stores the predictions. All of this happens during server startup, so the predictions are pre-computed and ready to serve instantly when a user asks a question.

**`reload(self, data_path)`** — Repeats the entire initialization sequence with a new CSV file. This method is called by the `/api/upload/csv` endpoint after new sensor data is uploaded. It creates entirely new DataLoader and AnomalyDetector instances (rather than modifying existing ones), ensuring a clean state.

**`run_analysis(self)`** — Counts the total number of samples, the number flagged as anomalies (predictions == -1), and the number flagged as normal. Returns these as a dictionary.

**`generate_report(self)`** — Formats the analysis results into a multi-line text report including the total machines analyzed, normal count, anomaly count, and anomaly rate as a percentage. It appends a conditional assessment: if the anomaly rate is ≤ 2%, it declares normal operation; if ≤ 5%, it warns of minor anomalies requiring monitoring; if > 5%, it flags significant abnormal behavior.

**`answer_query(self, query)`** — This is the method called by the QueryRouter when a predictive query is detected. It inspects the query string for sub-keywords to determine the appropriate response format:

If "rate" is in the query, it returns the anomaly rate as a single-line percentage. If "summary" is in the query, it returns a comprehensive multi-paragraph report including current condition, performance insight, and future outlook, with the assessment varying based on the anomaly rate thresholds (less than 2%, less than 5%, or 5% and above). If "health" or "condition" is in the query, it returns a concise health status with the anomaly rate and a stability assessment. For all other queries, it falls through to `generate_report()` and returns the standard report format.

---

## 7. RAG Engine — Retrieval-Augmented Generation Pipeline

The RAG (Retrieval-Augmented Generation) pipeline enables the system to answer complex diagnostic and troubleshooting questions by retrieving relevant passages from uploaded technical documents and using a local LLM to synthesize answers grounded in that documentation. The pipeline consists of three classes across three files in the `backend/rag_module/` directory.

### 7.1 DocumentLoader (`document_loader.py`)

The `DocumentLoader` class handles the ingestion of raw PDF files and their transformation into small, semantically coherent text chunks suitable for vector embedding.

**`__init__(self, documents_path)`** — Stores the path to the directory containing PDF files and initializes a `RecursiveCharacterTextSplitter` from LangChain with two parameters: `chunk_size=500` and `chunk_overlap=100`.

The **chunk_size** of 500 characters means each chunk will contain roughly 80–120 words. This size was chosen because it is large enough to preserve a complete technical concept (a paragraph describing a failure mode, for instance) but small enough to fit into the LLM's context window alongside the query prompt without exceeding token limits.

The **chunk_overlap** of 100 characters means that each chunk shares 100 characters with the preceding chunk and 100 characters with the following chunk. This overlap is critically important for semantic coherence. Without overlap, a sentence that happens to fall exactly on a chunk boundary would be split into two fragments, neither of which would make sense on its own. With 100 characters of overlap, any cross-boundary content is duplicated in both chunks, guaranteeing that a semantic search can still find the complete concept regardless of which chunk is retrieved.

The `RecursiveCharacterTextSplitter` uses a hierarchy of separators to find the best split points: it first tries to split on double newlines (`\n\n`), then single newlines (`\n`), then spaces, and finally individual characters. This recursive hierarchy produces much cleaner chunk boundaries than a simple character-count split would.

**`load_documents(self)`** — Iterates over all files in the documents directory, filters for files with a `.pdf` extension, and loads each PDF using LangChain's `PyPDFLoader`. Each PDF is decomposed into a list of `Document` objects, one per page, where each Document contains the extracted text as `page_content` and metadata including the source file path and page number. All documents from all PDFs are aggregated into a single list.

**`split_documents(self, documents)`** — Takes the list of Document objects and passes them through the `RecursiveCharacterTextSplitter`, producing a much larger list of smaller Document objects (chunks). Each chunk retains the metadata from its parent document, allowing traceability back to the source.

### 7.2 VectorStoreManager (`vector_store.py`)

The `VectorStoreManager` class manages the lifecycle of the FAISS vector database, including creation, loading, updating, and querying.

**`__init__(self)`** — Initializes a HuggingFace embedding model using the `sentence-transformers/all-MiniLM-L6-v2` architecture. This is a compact (22.7M parameter) sentence transformer that maps arbitrary text strings into 384-dimensional dense vectors. Semantically similar text produces vectors with high cosine similarity. The model runs entirely locally on CPU — no API calls to external services are required. The `vector_store` attribute is initialized as `None`, and the default database path is set to `"vector_db"` (overridden to the absolute path in `main.py`).

**`create_or_load_vector_store(self, documents)`** — Implements a first-run vs. subsequent-run branching strategy. If the `vector_db/` directory already exists on disk, it loads the previously saved FAISS index using `FAISS.load_local()` with `allow_dangerous_deserialization=True` (required because FAISS indexes are stored as pickle files). If the directory does not exist, it creates a new FAISS index from the provided document chunks using `FAISS.from_documents()`, which embeds every chunk and builds an in-memory index, then saves the index to disk using `save_local()`. This strategy avoids re-embedding the entire document corpus on every server restart — a process that can take several minutes for large document collections.

**`add_documents(self, chunks)`** — Appends new document chunks to the existing FAISS index. If no index exists yet (edge case), it creates one from scratch using `FAISS.from_documents()`. Otherwise, it calls `self.vector_store.add_documents(chunks)`, which embeds the new chunks and inserts them into the existing index data structure. After adding, the updated index is immediately saved to disk, persisting the changes.

**`similarity_search(self, query, k=3)`** — Takes a natural language query string, embeds it using the same HuggingFace model, and performs an approximate nearest-neighbor search against the FAISS index. Returns the `k` most similar document chunks (default: 3). The similarity metric used by FAISS in this configuration is L2 (Euclidean) distance, though the MiniLM embeddings are normalized such that L2 distance and cosine similarity produce equivalent rankings.

### 7.3 How FAISS Enables Similarity Search

FAISS (Facebook AI Similarity Search) is an open-source library developed by Meta for efficient similarity search in high-dimensional vector spaces. When the system indexes a document, each text chunk is converted into a 384-dimensional floating-point vector. FAISS stores these vectors in an optimized data structure that allows finding the `k` nearest vectors to any query vector in sub-linear time, even across millions of vectors. For the dataset sizes in this application (thousands of chunks from four PDFs), the search is effectively instantaneous.

The key advantage of using FAISS over a simple brute-force comparison is that it provides infrastructure for scaling: if the document corpus grows from a handful of manuals to thousands, FAISS can use quantization and inverted file indexes to maintain fast retrieval times. In the current implementation, LangChain's FAISS wrapper uses a flat (exact) index for simplicity and accuracy.

### 7.4 RAGEngine (`rag_engine.py`)

The `RAGEngine` class is the final stage of the RAG pipeline, responsible for constructing the LLM prompt, calling the Ollama API, and cleaning the response.

**`__init__(self, vector_manager, model="tinyllama")`** — Stores a reference to the VectorStoreManager and configures the LLM model name to `"tinyllama"`. TinyLlama is a 1.1B parameter language model small enough to run on consumer hardware without a GPU.

**`query(self, question)`** — Executes the full retrieval-then-generate sequence:

**Step 1 — Retrieval.** Calls `self.vector_manager.similarity_search(question, k=3)` to retrieve the three most relevant text chunks from the FAISS index.

**Step 2 — Context Assembly.** Joins the three chunks' `page_content` into a single string separated by double newlines. This context string is then capped at 1500 characters to prevent overwhelming the LLM's limited context window.

**Step 3 — Prompt Construction.** Builds a structured prompt that instructs the LLM to assume the role of an "industrial maintenance expert" and use **ONLY** the provided context to answer the question. The prompt explicitly requests a structured answer with three sections: "Main Causes", "Contributing Factors", and "Recommended Actions". The context is further trimmed to 900 characters within the prompt to leave room for the LLM's own generation. The prompt also includes negative instructions: "Do not repeat the question" and "Do not add unnecessary phrases."

**Step 4 — LLM Invocation.** Calls `ollama.chat()` with the configured model name and a single user-role message containing the constructed prompt. Ollama handles the actual inference on the local machine.

**Step 5 — Response Cleaning.** The raw LLM output is post-processed line by line. Any line containing filler phrases (case-insensitive match for "sure", "question:", "here", or "according") is removed. This heuristic cleaning reduces the common tendency of small LLMs to prepend their answers with social pleasantries or meta-commentary. The remaining lines are joined and stripped of leading/trailing whitespace.

### 7.5 How Hallucination Is Controlled

The system employs three layers of hallucination mitigation. First, the prompt explicitly states "Use ONLY the information from the context below," establishing a hard constraint on the LLM's knowledge boundary. Second, the prompt mandates a specific output structure (causes, factors, actions), which discourages the LLM from generating speculative or tangential content. Third, the context window is deliberately limited to 900 characters, which provides enough information for a grounded answer but not enough room for the LLM to elaborate beyond the evidence. While these measures significantly reduce hallucination, they cannot eliminate it entirely — a known limitation of all prompt-engineering-based approaches with small language models.

---

## 8. Query Router — Intent Detection and Dispatch

The `QueryRouter` class in `backend/router/query_router.py` is the system's central decision-making component. It receives every user message and determines which engine should handle it.

### 8.1 How Intent Detection Works

The router uses a deterministic, keyword-matching approach to classify user intent. When a query arrives, it is immediately converted to lowercase to enable case-insensitive matching. Two hardcoded lists of keywords define the classification boundaries:

**RAG Keywords (checked first, higher priority):** `"why"`, `"cause"`, `"reason"`, `"how"`, `"what causes"`, `"explain"`, `"prevent"`, `"maintenance"`, `"failure"`

**Predictive Keywords (checked second):** `"anomaly"`, `"abnormal"`, `"status"`, `"health"`, `"condition"`, `"rate"`, `"report"`, `"summary"`

The routing logic proceeds as follows. The router iterates through the RAG keyword list using Python's `any()` function with the `in` operator. If any RAG keyword is found as a substring of the lowercase query, the message is dispatched to `self.rag_engine.query()` and the response is prefixed with "Knowledge-Based Answer:". If no RAG keyword matches, the router then checks the predictive keyword list. If any predictive keyword is found, the message is dispatched to `self.predictive_engine.answer_query()` and prefixed with "Predictive Maintenance Result:". If neither list produces a match, the message defaults to the RAG Engine.

### 8.2 Why Keyword-Based Routing Was Chosen

The keyword approach was deliberately chosen over deploying a secondary machine learning model (such as a text classifier or a smaller LLM) for intent classification. The advantages of this design decision are: zero additional latency (simple string matching is O(n) in keyword count), zero dependency on additional model files or compute resources, fully deterministic behavior that is easy to debug and test, and no risk of misclassification due to model drift. For an industrial application where reliability and predictability are critical, a deterministic router provides stronger guarantees than a probabilistic one.

### 8.3 Limitations of the Current Routing

The primary limitation is **phrasing brittleness**. The router has no understanding of semantics — it relies entirely on the presence or absence of specific substrings. This creates several problematic scenarios. A query like "Can you provide a summary of the causes?" contains both "summary" (predictive keyword) and "cause" (RAG keyword), but because RAG keywords are checked first, it would be routed to the RAG Engine — which might be the correct behavior, but the decision is based on keyword ordering rather than true understanding. A query like "Is the motor working fine?" contains no keywords from either list and would default to the RAG Engine, even though it is more naturally a health/status question. Additionally, multi-word keywords like "what causes" are checked as substrings, meaning they could match within unexpected sentence structures.

---

## 9. Frontend — React + Vite User Interface

The frontend is a modern single-page application (SPA) built with **React 19** and bundled using **Vite 8**. It provides a polished, dark-themed chat interface with an integrated sidebar for uploading data files.

### 9.1 Entry Point and Configuration

The application is bootstrapped from `frontend/index.html`, which defines a minimal HTML5 document with a single `<div id="root">` container. The Vite bundler (`vite.config.js`) is configured with the `@vitejs/plugin-react` plugin to enable JSX transformation and React Fast Refresh during development. The React application is mounted by `main.jsx`, which renders the `<App />` component inside `<StrictMode>` into the root DOM element.

### 9.2 Global Styling (`index.css`)

The global stylesheet loads the **Inter** font from Google Fonts with weights 300–700. It sets the body background to a deep navy (`#0a0e1a`), text color to a light gray (`#e4e6eb`), and enables anti-aliased font rendering. Custom scrollbar styles are defined with a thin, semi-transparent purple thumb (`rgba(108, 99, 255, 0.3)`) on a transparent track. The CSS Universal Selector (`*`) resets margins, padding, and sets `box-sizing: border-box` globally.

### 9.3 App Component (`App.jsx`)

The `App` component is the sole component in the application. It manages all state, network requests, and UI rendering. It communicates with the backend at `http://localhost:8000/api`.

**State Variables:**

The component manages five state variables using React's `useState` hook. The `messages` array stores the full conversation history as objects with `role` (either "user" or "assistant") and `content` (the text string) properties. The `input` string holds the current value of the chat text field. The `loading` boolean controls the loading animation and disables input while an API call is in flight. The `pdfToast` and `csvToast` objects hold temporary upload notification data (type and message), or `null` when no notification is active. A `messagesEndRef` React ref is attached to an invisible div at the bottom of the message list and used with a `useEffect` hook to auto-scroll the conversation to the latest message whenever the messages array or loading state changes.

**Chat Flow:** When the user submits a message (via form submission), `sendMessage()` trims the input, immediately appends a user message to the conversation, clears the input field, sets `loading` to `true` (which shows a bouncing dot animation), sends a POST to `/api/chat`, appends the AI response to the conversation, and sets `loading` to `false`. If the fetch fails (backend unreachable), a warning message is appended instead.

**PDF Upload:** The `handlePdfUpload()` function creates a `FormData` with the selected file, POSTs it to `/api/upload/pdf`, and displays a toast notification (green for success, red for error). The toast auto-dismisses after 5 seconds via `setTimeout`.

**CSV Upload:** The `handleCsvUpload()` function works identically but POSTs to `/api/upload/csv`.

**Welcome Screen:** When no messages exist, a welcome panel is shown with a floating wrench icon, a "How can I help?" heading, and three clickable hint chips: "Anomaly rate", "High torque causes", and "Health summary". Clicking a hint populates the input field with the corresponding pre-written query, allowing the user to send it with one click.

### 9.4 Visual Design (`App.css`)

The application uses a sidebar + main panel layout occupying the full viewport height (100vh). The sidebar is 320px wide with a gradient background from dark navy (`#0f1425`) to the page background. Upload cards have rounded corners (16px), subtle glass-effect borders, and hover animations that shift the border to purple, lift the card with `translateY(-1px)`, and add a shadow. The main chat area uses a flex column layout with a gradient header containing the title, a "System Online" badge with a pulsing green dot, and the message list. User messages are right-aligned with a purple gradient background and rounded corners (20px top, 4px bottom-right). Assistant messages are left-aligned with a dark glass background and a faint white border. Five CSS animations are defined: `messageIn` (message slide-in from below), `fadeSlideIn` (toast notification fade-in), `bounce` (loading dots sequential bounce), `pulse` (status indicator opacity pulse), and `float` (welcome icon vertical float).

---

## 10. Streamlit Interface (Legacy/Alternative)

The file `interface/chat_interface.py` provides an alternative frontend using **Streamlit**, a Python-native web framework for data applications. This interface replicates the same functionality as the React frontend but runs as a standalone Python application that directly imports and calls the backend modules — bypassing the FastAPI server entirely.

The Streamlit interface uses `st.session_state` to persist the router, engines, and conversation history across page rerenders (Streamlit re-executes the entire script on every user interaction). On the first render, the `load_system()` function initializes the PredictiveMaintenanceEngine, VectorStoreManager, RAGEngine, and QueryRouter, storing them in session state. On subsequent renders, the cached instances are retrieved directly. The sidebar provides `st.file_uploader` widgets for PDFs and CSVs with the same validation logic as the FastAPI endpoints — PDF uploads trigger document chunking and FAISS index updates, while CSV uploads trigger schema validation and predictive engine retraining. The main area displays a chat interface using Streamlit's built-in `st.chat_message()` containers and `st.chat_input()` widget, with a `st.spinner("Thinking...")` shown while the router processes a query. The full conversation history is maintained in `st.session_state.messages` and rendered on every rerun.

This Streamlit interface can be used independently by running `streamlit run interface/chat_interface.py` from the project root, without needing the FastAPI backend or the React frontend. It serves as a simpler, self-contained alternative for situations where the full-stack setup is not desired.

---

## 11. API Reference — All Endpoints

### `POST /api/chat`

**Purpose:** Process a natural language query and return an AI-generated response.

**Request Body (JSON):**
```json
{
  "message": "What is the current anomaly rate?"
}
```

**Response Body (JSON):**
```json
{
  "response": "Predictive Maintenance Result:\n\nAnomaly Rate: 5.00%"
}
```

**Internal Flow:** message → `QueryRouter.route()` → keyword matching → either `PredictiveMaintenanceEngine.answer_query()` or `RAGEngine.query()` → prefixed response string.

---

### `POST /api/upload/pdf`

**Purpose:** Upload a PDF document to expand the RAG knowledge base.

**Request Body:** Multipart form data with a single `file` field.

**Validation:** Rejects files that do not end with `.pdf`.

**Response Body (JSON) — Success:**
```json
{
  "success": true,
  "message": "manual.pdf added to knowledge base (47 chunks indexed)."
}
```

**Response Body (JSON) — Failure:**
```json
{
  "success": false,
  "message": "Only PDF files are accepted."
}
```

**Internal Flow:** file bytes → save to `data/documents/` → `PyPDFLoader` → `RecursiveCharacterTextSplitter` (500 chars, 100 overlap) → `VectorStoreManager.add_documents()` → FAISS index updated and saved to disk.

---

### `POST /api/upload/csv`

**Purpose:** Upload new sensor data to retrain the predictive maintenance model.

**Request Body:** Multipart form data with a single `file` field.

**Validation:** Rejects files that do not end with `.csv`. Also validates that the CSV contains all five required sensor columns.

**Required Columns:**

| Column Name | Unit |
|---|---|
| `Air temperature [K]` | Kelvin |
| `Process temperature [K]` | Kelvin |
| `Rotational speed [rpm]` | RPM |
| `Torque [Nm]` | Newton-meters |
| `Tool wear [min]` | Minutes |

**Response Body (JSON) — Success:**
```json
{
  "success": true,
  "message": "Sensor data updated (10000 rows). Model retrained."
}
```

**Response Body (JSON) — Missing Columns:**
```json
{
  "success": false,
  "message": "CSV is missing required columns: Torque [Nm], Tool wear [min]"
}
```

**Internal Flow:** file bytes → `pd.read_csv()` → column validation → write to `data/sensor_data.csv` → `PredictiveMaintenanceEngine.reload()` → new DataLoader → new AnomalyDetector → train → predict.

---

## 12. Test Suite

The `backend/tests/` directory contains seven test scripts that validate each subsystem independently. These are functional test scripts (not unit tests using pytest); they are run directly via `python tests/test_<name>.py` from within the `backend/` directory.

| Test File | What It Tests |
|---|---|
| `test_loader.py` | Loads `sensor_data.csv` via `DataLoader`, extracts sensor features, prints the first 5 rows to verify correct column selection and type coercion. |
| `test_anomaly.py` | Loads sensor data, trains an `AnomalyDetector`, runs `detect()`, and prints the total sample count, anomaly count, and normal count. |
| `test_predictive_engine.py` | Instantiates a full `PredictiveMaintenanceEngine`, calls `generate_report()`, and prints the formatted text report. |
| `test_document_loader.py` | Loads all PDFs from the documents directory, splits them into chunks, and prints the total document count, chunk count, and the content of the first chunk. |
| `test_vector_store.py` | Loads and chunks PDFs, creates a FAISS vector store, runs a similarity search for "What causes high torque in machines?", and prints the top retrieved chunks. |
| `test_rag_engine.py` | Executes the full RAG pipeline: loads PDFs → chunks → creates vector store → initializes RAG engine with TinyLlama → queries "Why does high torque occur in machines?" → prints the AI response. |
| `test_router.py` | Sets up both the predictive engine and the RAG engine, creates a QueryRouter, and tests two queries: "Is the machine behaving abnormally?" (should route to predictive) and "What causes high torque in machines?" (should route to RAG). |

---

## 13. Technology Stack and Dependencies

### Backend (Python)

| Category | Technology | Version | Purpose |
|---|---|---|---|
| Web Framework | FastAPI | 0.115.0 | REST API server |
| ASGI Server | Uvicorn | 0.30.0 | Serves FastAPI in development and production |
| ML Framework | scikit-learn | 1.8.0 | Isolation Forest anomaly detection |
| Data Processing | pandas | 2.3.3 | CSV loading and DataFrame manipulation |
| Numerical Computing | numpy | 2.4.3 | Underlying array operations |
| LLM Orchestration | LangChain | 1.2.12 | Document loading, text splitting, FAISS integration |
| LLM Community | langchain-community | 0.4.1 | PyPDFLoader, HuggingFaceEmbeddings, FAISS wrapper |
| Text Splitting | langchain-text-splitters | 1.1.1 | RecursiveCharacterTextSplitter |
| Vector Database | faiss-cpu | 1.13.2 | Similarity search on embeddings |
| Embeddings | sentence-transformers | 5.3.0 | all-MiniLM-L6-v2 sentence embedding model |
| LLM Inference | ollama | 0.6.1 | Python client for local Ollama LLM server |
| Deep Learning | torch | 2.10.0 | Backend for sentence-transformers |
| Transformers | transformers | 5.3.0 | HuggingFace model loading infrastructure |
| PDF Parsing | pypdf | 6.8.0 | PDF text extraction |
| Validation | pydantic | 2.12.5 | Request/response schema validation |
| File Upload | python-multipart | 0.0.9 | Multipart form data parsing |
| Alternative UI | streamlit | 1.55.0 | Streamlit chat interface |

### Frontend (JavaScript)

| Category | Technology | Version | Purpose |
|---|---|---|---|
| UI Library | React | 19.2.4 | Component-based user interface |
| DOM Renderer | react-dom | 19.2.4 | React DOM reconciliation |
| Bundler | Vite | 8.0.4 | Development server and production bundler |
| JSX Transform | @vitejs/plugin-react | 6.0.1 | React JSX/TSX compilation |
| Linting | ESLint | 9.39.4 | Code quality and error checking |
| Font | Inter (Google Fonts) | — | Typography via CSS @import |

### External Runtime Dependencies

| Dependency | Description |
|---|---|
| **Ollama** | Must be installed and running locally as a system service. TinyLlama model must be pulled (`ollama pull tinyllama`). |
| **Python 3.12** | Required runtime for the backend and all ML libraries. |
| **Node.js** | Required for the React frontend build toolchain and Vite dev server. |

---

## 14. How to Run the Project

### Prerequisites

Ensure the following are installed on your system: Python 3.12+, Node.js 18+, and Ollama with the TinyLlama model pulled (`ollama pull tinyllama`). Ollama must be running as a background service before starting the backend.

### Step 1 — Create and Activate Virtual Environment

```powershell
cd C:\Users\agarw\Downloads\interface_11
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2 — Install Python Dependencies

```powershell
pip install -r requirements.txt
```

### Step 3 — Start the Backend (Terminal 1)

```powershell
cd backend
python -m uvicorn main:app --reload
```

The server starts on `http://localhost:8000`. On the first run, it will take extra time to build the FAISS index from the PDF documents. The terminal will display "Creating vector database (first time only)..." followed by "INFO: Application startup complete".

### Step 4 — Start the Frontend (Terminal 2)

```powershell
cd frontend
npm install
npm run dev
```

The Vite dev server starts on `http://localhost:5173`. Open this URL in your browser to access the chat interface.

### Alternative — Run Streamlit Interface (No Frontend Required)

```powershell
cd interface_11
streamlit run interface/chat_interface.py
```

This launches a self-contained chat application at `http://localhost:8501` that directly imports the backend modules without needing the FastAPI server.

---

## 15. System Strengths

The most notable strength of this architecture is its **complete computational independence from external cloud services**. The embedding model (MiniLM), the vector database (FAISS), and the generative language model (TinyLlama via Ollama) all run entirely on the local machine. This means sensitive industrial sensor data and proprietary maintenance manuals never leave the operator's network, satisfying strict data sovereignty and air-gap requirements common in critical infrastructure environments.

The **real-time adaptability** of both engines is another significant strength. When new sensor data is uploaded, the entire predictive model is retrained in seconds without requiring a server restart or any manual intervention. When new documentation is uploaded, the FAISS index is incrementally updated with the new content immediately, making the RAG engine capable of answering questions about documents that were added minutes ago.

The **modular architecture** cleanly separates concerns. The data loading, anomaly detection, document ingestion, vector storage, LLM interaction, and routing logic are each encapsulated in their own class with well-defined interfaces. This makes it straightforward to replace any single component (for example, swapping Isolation Forest for a different ML algorithm, or switching from TinyLlama to a larger model) without affecting the rest of the system.

The **dual-interface approach** (React + Streamlit) provides flexibility. The React frontend offers a polished, production-quality user experience suitable for deployment, while the Streamlit interface offers a lightweight alternative that can be spun up quickly for testing, demonstrations, or environments where Node.js is not available.

---

## 16. System Limitations

The **keyword-based routing** is the most significant limitation. The router has no semantic understanding — it performs simple substring matching against hardcoded word lists. This means that paraphrased queries, synonyms, or queries that combine both analytical and diagnostic intent can be misrouted. A question like "Explain the current health status" contains both "explain" (RAG keyword, higher priority) and "health" (predictive keyword), and would be incorrectly routed to the RAG Engine even though the user is asking about live sensor health.

The **Isolation Forest model operates on individual rows without any temporal context**. It treats each row of sensor data as an independent observation, which means it cannot detect gradual trends like slowly increasing temperatures or progressive tool degradation over time. True predictive maintenance requires time-series analysis that accounts for sequential dependencies.

The **TinyLlama model (1.1B parameters) is extremely constrained** in its reasoning capabilities. While adequate for simple extraction and reformatting of context, it struggles with complex multi-step reasoning, nuanced technical explanations, and maintaining coherent long-form answers. The 900-character context limit further restricts the amount of evidence the model can consider when answering questions.

The **FAISS index uses a flat (exact) search**, which is perfectly suitable for the current corpus size (four PDFs producing thousands of chunks) but would become increasingly slow as the document collection scales to tens of thousands of PDFs. Additionally, the system does not implement any metadata filtering on the FAISS queries — it cannot restrict retrieval to specific documents, date ranges, or equipment types.

The **data persistence strategy relies entirely on the local filesystem**. Sensor data is stored as a single CSV file that is overwritten entirely on each upload. The FAISS index is stored as binary files on disk. There is no database, no versioning, no concurrent access control, and no backup mechanism. In a multi-user production environment, simultaneous CSV uploads could cause race conditions and data corruption.

---

## 17. Potential Improvements

**Semantic Intent Classification.** Replace the keyword-based router with a lightweight intent classification model (such as a fine-tuned DistilBERT or a zero-shot classifier) that can understand the semantic meaning of queries regardless of specific word choices. This would dramatically improve routing accuracy for paraphrased, ambiguous, or compound queries.

**Time-Series Anomaly Detection.** Supplement or replace the Isolation Forest with temporal models such as LSTM Autoencoders, Temporal Convolutional Networks, or Transformer-based time-series models that can detect gradual degradation patterns, seasonal variations, and sequential anomaly sequences that the current row-independent model misses entirely.

**Model Upgrade Path.** Replace TinyLlama with a more capable local LLM such as Mistral 7B, Llama 3 8B, or Phi-3 Mini. These models offer dramatically better reasoning, instruction-following, and factual grounding while still running locally on consumer-grade GPUs. The Ollama integration makes this a configuration-only change (`model="mistral"` instead of `model="tinyllama"`).

**Database-Backed Persistence.** Migrate from flat file storage to a proper database. Use PostgreSQL with the pgvector extension for vector storage (replacing FAISS files on disk), and use a standard relational database for sensor data, upload history, and user sessions. This would enable concurrent access, transactional safety, and query-level metadata filtering.

**Multi-Turn Conversation Memory.** The current system treats each message as an independent query with no memory of previous exchanges. Implementing a conversation buffer (using LangChain's ConversationBufferMemory or a simple sliding window of previous messages) would allow the assistant to handle follow-up questions like "Tell me more about that" or "What about the second cause you mentioned?"

**Authentication and Multi-Tenancy.** Add user authentication and role-based access control to support multiple operators accessing the system concurrently, each with potentially different document access levels and sensor data scopes.

**Monitoring and Observability.** Integrate structured logging, request tracing (e.g., via LangSmith, which is already present in the requirements), and real-time dashboards to monitor query latency, routing accuracy, model confidence, and system health in production.

---

*This document reflects the complete codebase as of April 2026. Every file, function, endpoint, and design decision described herein is derived directly from the source code in the `interface_11` repository.*
