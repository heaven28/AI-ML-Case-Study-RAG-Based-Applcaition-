# AI/ML RAG Case Study API

A production-ready **Retrieval-Augmented Generation (RAG)** API built with **FastAPI**, **Elasticsearch**, and **Ollama**.

This service demonstrates a robust AI architecture that:
1. **Ingests** documents into a vector/keyword database.
2. **Retrieves** relevant context based on user queries.
3. **Generates** answers using a local Large Language Model (Mistral/Llama) via an OpenAI-compatible interface.
4. **Handles failures gracefully** by falling back to heuristic extraction if the AI model crashes.

---

## 🛠️ Tech Stack

- **API Framework:** FastAPI (Python 3.10+ recommended)
- **Database:** Elasticsearch 8.x (Dockerized)
- **LLM Inference:** Ollama (Local)
- **Libraries:**
  - `openai` (standard SDK)
  - `elasticsearch` (async client)
  - `uvicorn`

---

## 📋 Prerequisites

Before running the project, ensure you have the following installed:

1. **Python 3.8+**
2. **Docker Desktop** (required for Elasticsearch)
3. **Ollama** – download from https://ollama.com

---

## 🚀 Step-by-Step Setup Guide

### Phase 1: Infrastructure Setup

#### 1. Start Elasticsearch (Database)

Run the following Docker command to start a single-node Elasticsearch instance:

```bash
docker run -d \
  -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  docker.elastic.co/elasticsearch/elasticsearch:8.11.0
```

⏳ Wait ~30 seconds for Elasticsearch to fully start.

---

#### 2. Start Ollama (AI Engine)

Open a new terminal window and run:

```bash
ollama serve
```

Keep this terminal running.

---

#### 3. Download the AI Model

In another terminal window, pull the Mistral model:

```bash
ollama pull mistral
```

---

### Phase 2: Application Setup

#### 1. Create a Virtual Environment

From the project root directory:

```bash
# Windows
python -m venv venv
venv\\Scripts\\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

---

#### 2. Install Dependencies

Ensure `requirements.txt` is present, then run:

```bash
pip install -r requirements.txt
```

---

#### 3. Run the API Server

Start the FastAPI application:

```bash
uvicorn main:app --reload
```

✅ You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

---

## 📖 How to Use

The easiest way to test the API is via **Swagger UI**:

👉 Open http://127.0.0.1:8000/docs in your browser

---

### 1. Ingest a Document

Use the **POST `/documents`** endpoint to add knowledge to the system.

**Request Payload:**

```json
{
  "id": "doc_101",
  "text": "FastAPI is a modern, fast (high-performance), web framework for building APIs with Python 3.8+.",
  "metadata": {"category": "tech"}
}
```

---

### 2. Ask a Question

Use the **POST `/qa`** endpoint to query the ingested documents.

**Request Payload:**

```json
{
  "question": "What is FastAPI?"
}
```

**Sample Response:**

```json
{
  "answer": "FastAPI is a modern, high-performance web framework...",
  "sources": [{"id": "doc_101", "score": 1.5}],
  "reasoning_trace": "Integrated in answer"
}
```

---

## 🧪 Testing Failure Resilience (Graceful Degradation)

To demonstrate the **production readiness** of this API, you can simulate an AI dependency failure:

1. **Stop Ollama**
   - Go to the terminal running `ollama serve`
   - Press **Ctrl + C**

2. **Send the Same `/qa` Request Again**

3. **Observe the Result**
   - The API does **not** crash (no 500 error)
   - Instead, it returns a fallback response:

```json
{
  "answer": "**Note:** The AI model is currently unavailable. Here is the most relevant information..."
}
```

✅ This confirms the system handles critical dependency failures gracefully.

---

## 🔧 Troubleshooting

- **Error: connection refused (Elasticsearch)**
  - Ensure Docker is running
  - Verify the container is up using `docker ps`

- **Error: model 'mistral' not found**
  - Run `ollama pull mistral` before starting the API

- **Error: 404 Not Found (LLM)**
  - Ensure the OpenAI-compatible endpoint is set to:
    - `http://localhost:11434/v1` in `main.py`

---

## ✅ Notes

- This project is designed as a **case study for production-grade RAG systems**
- Local-first architecture ensures **data privacy** and **low-latency inference**
- Can be extended with embeddings, reranking, auth, or streaming responses

---

Happy building 🚀

