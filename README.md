# AI Data Analyst (CSV Auditor & Conversational Analyst)

An AI-powered data analysis web application with a **JavaScript (React + Vite)** frontend, a **Python (FastAPI)** backend, and a dedicated **Model (`modal/`)** layer for LLM, RAG, and Pandas DataFrame agent logic.

Users upload a CSV file to automatically audit data quality issues, receive exact Python/Pandas fix commands guided by retrieved cleaning rules (RAG), preview their dataset, and ask natural-language questions answered through real Pandas computations.

---

## Tech Stack & Specific Technologies Used

### 1. Frontend (`frontend/`)
- **React (`^18.3.1`) & ReactDOM (`^18.3.1`)**: Component-based UI built with React hooks (`useState`, `useRef`) in `frontend/src/App.jsx` for drag-and-drop CSV upload, KPI metrics, tabbed inspection views (Audit & Fixes, Data Preview, RAG Rules), clipboard copy actions, and a conversational chat thread.
- **Vite (`^6.0.5`) + `@vitejs/plugin-react` (`^4.3.4`)**: Fast ESM development server (`port 5173`) and production bundler configured in `frontend/vite.config.js`.
- **Axios (`^1.7.9`)**: HTTP client sending `multipart/form-data` CSV uploads to `POST /upload` and JSON queries to `POST /chat`.
- **Custom CSS (`frontend/src/styles.css`)**: Dark-mode data-studio styling using CSS custom properties, CSS Grid/Flexbox, sticky table headers, and responsive breakpoints without external CSS frameworks.

### 2. Backend (`backend/`)
- **FastAPI (`0.115.12`)**: REST API server in `backend/app/main.py` exposing `GET /health`, `POST /upload`, and `POST /chat`, using `UploadFile` (`python-multipart`) and `CORSMiddleware` configured from `FRONTEND_URL`.
- **Uvicorn**: ASGI server running `backend.app.main:app`.
- **Pydantic (`BaseModel`, `Field`)**: Typed request/response validation schemas in `backend/app/schemas.py` (`UploadResponse`, `AuditIssue`, `RetrievedRule`, `ChatRequest`, `ChatResponse`, `HealthResponse`).
- **In-Memory Session Store (`backend/app/state.py`)**: Python `@dataclass` (`DatasetSession`) guarded by `threading.Lock` holding a copy of the active `pd.DataFrame`, filename, and UTC upload timestamp.
- **python-dotenv**: Loads shared configuration from the root `.env` file.

### 3. AI & Data Engine (`modal/`)
- **Google Gemini via `langchain-google-genai`**:
  - **Chat LLM (`ChatGoogleGenerativeAI`)**: Configured with `GEMINI_MODEL` (default `gemini-2.5-flash`) in `modal/services/llm_provider.py`—used at `temperature=0.1` for structured JSON CSV audit reports and `temperature=0.0` for deterministic Pandas DataFrame agent tool calling.
  - **Embeddings (`GoogleGenerativeAIEmbeddings`)**: Configured with `EMBEDDING_MODEL` (default `models/embedding-001`) to embed domain cleaning rules.
- **RAG Vector Store (`langchain-chroma` + `chromadb`)**:
  - Persists rule documents parsed from `modal/knowledge/cleaning_rules.txt` (`RULE-001` through `RULE-010`) into the `"cleaning_rules"` collection inside `modal/chroma_db/`.
  - Runs `vector_store.similarity_search(...)` based on the detected audit issues (with an automatic local keyword-matching fallback if `GOOGLE_API_KEY` is not yet configured).
- **Pandas (`pandas`) Deterministic Auditor (`modal/services/csv_auditor.py`)**:
  - Scans for missing value counts & percentages, exact duplicate rows, column dtypes, empty rows/columns, constant (zero-variance) columns, non-snake-case column headers, leading/trailing whitespace, mixed string casing, currency/percent/comma-formatted numbers stored as text, date strings stored as text, IQR statistical outliers (`1.5 × IQR`), and negative values.
  - Generates deterministic fallback fixes if the Gemini API key is unconfigured or unavailable.
- **Conversational DataFrame Agent (`langchain-experimental` + `langchain`)**:
  - Uses `create_pandas_dataframe_agent` with `agent_type="tool-calling"`, `allow_dangerous_code=True`, `return_intermediate_steps=True`, and `handle_parsing_errors=True` in `modal/services/analyst_agent.py` to execute real Python/Pandas expressions on `df` and return both the analyst answer and the executed Pandas code snippets.

---

## Folder Structure

```text
ai-data-analyst/
├── .env                          # Shared environment variables (API keys, ports, paths)
├── README.md                     # Project guide and architecture documentation
│
├── frontend/                     # JavaScript (React + Vite) UI
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── main.jsx
│       ├── styles.css
│       └── App.jsx               # Upload, preview table, error/fix report, and chat UI
│
├── backend/                      # Python FastAPI server (API layer only)
│   ├── __init__.py
│   ├── requirements.txt
│   └── app/
│       ├── __init__.py
│       ├── main.py               # FastAPI app setup, CORS, and route registration
│       ├── schemas.py            # Pydantic request/response models
│       └── state.py              # Thread-safe active uploaded DataFrame in memory
│
└── modal/                        # AI & Data Engine (LLM, RAG, Pandas Agent)
    ├── __init__.py
    ├── requirements.txt
    ├── knowledge/
    │   └── cleaning_rules.txt    # 10 cleaning rules (RULE-001..RULE-010) indexed into ChromaDB
    ├── chroma_db/                # Persisted ChromaDB vector store (auto-created on first RAG run)
    └── services/
        ├── __init__.py
        ├── llm_provider.py       # Initializes ChatGoogleGenerativeAI & GoogleGenerativeAIEmbeddings
        ├── csv_auditor.py        # Pandas error scan + ChromaDB RAG lookup + LLM fix commands
        └── analyst_agent.py      # LangChain create_pandas_dataframe_agent Q&A service
```

---

## Step-by-Step Setup & Run

### Step 1: Configure `.env`
Open `.env` in the project root and replace `your_gemini_api_key_here` with your real `GOOGLE_API_KEY`:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=models/embedding-001
CHROMA_PERSIST_DIR=./modal/chroma_db
CLEANING_RULES_PATH=./modal/knowledge/cleaning_rules.txt
FRONTEND_URL=http://localhost:5173
BACKEND_PORT=8000
```

### Step 2: Install Python Dependencies (`modal/` and `backend/`)
From the project root:
```bash
pip install -r modal/requirements.txt -r backend/requirements.txt
```

### Step 3: Start the Backend Server
Run from the project root so Python can resolve both `backend` and `modal`:

- **Windows PowerShell:**
  ```powershell
  $env:PYTHONPATH="."; uvicorn backend.app.main:app --reload --port 8000
  ```
- **macOS / Linux (bash/zsh):**
  ```bash
  PYTHONPATH=. uvicorn backend.app.main:app --reload --port 8000
  ```

### Step 4: Start the JavaScript Frontend
In a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open the Vite local URL shown in the terminal (typically `http://localhost:5173`).

---

## API Endpoints

| Method & Path | Input | Behavior |
| :--- | :--- | :--- |
| `GET /health` | None | Returns server status, whether a CSV dataset is loaded, active filename, and whether `GOOGLE_API_KEY` is configured. |
| `POST /upload` | `multipart/form-data` (`file`: `.csv`) | Parses CSV (UTF-8 / Latin-1 fallback), stores `df` in `state.py`, runs `audit_dataframe(df)` (Pandas checks + ChromaDB RAG + Gemini), and returns 20 preview rows, stats, issues, Pandas commands, and Markdown report. |
| `POST /chat` | JSON `{ "question": "..." }` | Runs `ask_dataframe_question(df, question)` via LangChain's Pandas DataFrame agent and returns `{ "answer", "executed_code", "filename" }`. |

---

## Debugging Guide by Folder

| Symptom | Where to Look First | What to Check |
| :--- | :--- | :--- |
| API key or model errors | `.env`, `modal/services/llm_provider.py` | Confirm `.env` is in the project root and `GOOGLE_API_KEY` is set to a valid key. |
| Wrong or missing cleaning rules | `modal/knowledge/cleaning_rules.txt`, `modal/services/csv_auditor.py` | Verify rule formatting (`[RULE-XXX]`) and check `CHROMA_PERSIST_DIR`. |
| Bad answers to data questions | `modal/services/analyst_agent.py` | `verbose=True` logs the agent's thought/tool calls; inspect `executed_code` in the UI or response. |
| CORS error, 404/422, or missing DataFrame | `backend/app/main.py`, `backend/app/state.py`, `backend/app/schemas.py` | Ensure `FRONTEND_URL` matches Vite's origin and `/upload` succeeded before `/chat`. |
| UI upload or rendering issues | `frontend/src/App.jsx`, `frontend/src/styles.css` | Check browser DevTools Network/Console tabs for backend status codes and payloads. |

---

## Future Improvements
- **Session Isolation**: Replace the single in-memory `DatasetSession` in `backend/app/state.py` with a `session_id`-keyed dictionary so multiple browser tabs/users do not overwrite each other's CSV.
- **Apply Fixes Endpoint**: Add a `POST /apply-fixes` endpoint in `backend/app/main.py` to execute validated Pandas fixes and allow downloading the cleaned CSV.
- **Offline / Local LLM Option**: Swap `ChatGoogleGenerativeAI` in `modal/services/llm_provider.py` for `ChatOllama` for local inference.
