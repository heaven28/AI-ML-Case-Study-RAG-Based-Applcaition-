# Design & Architecture Explanation

## 1. Architecture Overview

This solution implements a **Retrieval-Augmented Generation (RAG)** pipeline.

**Data Flow:**

1. **User Query**: Received via FastAPI (`/qa`).
2. **Retrieval**: The system queries **Elasticsearch** (BM25) to find the top 3 relevant document chunks.
3. **Prompting**: A prompt is constructed using the retrieved chunks along with the user question.
4. **Generation**: The prompt is sent to **Ollama (Local LLM)** via the OpenAI-compatible protocol.
5. **Response**: The LLM generates a reasoning trace and the final answer.

---

## 2. Key Design Decisions

### A. Local Inference (Ollama)

- **Decision**: Use local Mistral/Llama models instead of cloud-based LLM APIs.
- **Reasoning**:
  - Ensures zero inference cost
  - Provides complete data privacy
  - Removes dependency on external API availability (avoids 404/429 failures)
  - Improves reliability for offline and enterprise environments

---

### B. OpenAI SDK Integration

- **Decision**: Use the standard `openai` Python SDK to communicate with Ollama.
- **Reasoning**:
  - Future-proofs the architecture
  - Enables seamless migration to Azure OpenAI, OpenAI GPT-4, or other providers
  - Only configuration (base URL / API key) changes — no code rewrite required

---

### C. Chain-of-Thought (CoT)

- **Decision**: Enforce structured `Reasoning:` steps in the model output.
- **Reasoning**:
  - Encourages step-by-step reasoning
  - Reduces hallucinations
  - Improves answer consistency and debuggability

---

## 3. Failure Strategy: Graceful Degradation

In real-world production systems, dependencies can and do fail.

This API is designed to:

- Catch LLM failures such as:
  - Out-of-memory (OOM)
  - Timeouts
  - Model unavailability
- Automatically switch to a **heuristic fallback mechanism**

Instead of returning a `500 Internal Server Error`, the system:

- Returns the most relevant Elasticsearch search results
- Clearly annotates the response to indicate the AI model is unavailable

This ensures:

- High system availability
- Predictable behavior under failure
- A true **production-grade RAG architecture**