import os
import logging
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from elasticsearch import AsyncElasticsearch
from openai import AsyncOpenAI

# --- 1. CONFIGURATION & LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ai-service")

# Configuration
ES_HOST = os.getenv("ES_HOST", "http://localhost:9200")
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "mistral"  # Ensure you ran `ollama pull mistral`

# --- 2. DATA MODELS (Pydantic) ---
class DocumentInput(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class QAQuery(BaseModel):
    question: str

class QAResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    reasoning_trace: str  # Captures the "Chain of Thought" or Error Context

# --- 3. SEARCH SERVICE (Elasticsearch) ---
class SearchService:
    """
    Handles retrieval of documents from Elasticsearch.
    Includes connection checks and error handling.
    """
    def __init__(self):
        self.es = AsyncElasticsearch(hosts=[ES_HOST])
        self.index_name = "documents"

    async def initialize_index(self):
        """Creates the index on startup if it doesn't exist."""
        try:
            if not await self.es.ping():
                logger.warning(f"⚠️  Elasticsearch at {ES_HOST} is NOT reachable.")
                return

            if not await self.es.indices.exists(index=self.index_name):
                await self.es.indices.create(
                    index=self.index_name,
                    body={"mappings": {"properties": {"text": {"type": "text"}}}}
                )
                logger.info(f"✅ Elasticsearch index '{self.index_name}' checked/created.")
        except Exception as e:
            logger.error(f"❌ Elasticsearch initialization failed: {e}")

    async def index_document(self, doc: DocumentInput):
        """Ingests a single document."""
        await self.es.index(index=self.index_name, id=doc.id, document=doc.model_dump())
        logger.info(f"Indexed document ID: {doc.id}")

    async def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Performs a lexical (BM25) search."""
        try:
            if not await self.es.ping():
                logger.error("Elasticsearch connection lost during search.")
                return []

            resp = await self.es.search(
                index=self.index_name,
                size=top_k,
                query={"match": {"text": query}}
            )
            return [
                {"id": hit["_id"], "text": hit["_source"]["text"], "score": hit["_score"]}
                for hit in resp['hits']['hits']
            ]
        except Exception as e:
            logger.error(f"Search operation failed: {e}")
            return []

# --- 4. AGENT SERVICE (RAG + Agentic Flow) ---
class AgentService:
    """
    Orchestrates the RAG flow: Retrieval -> Reasoning -> Generation.
    Uses Local Ollama (via OpenAI SDK) for privacy and zero cost.
    """
    def __init__(self, search_service: SearchService):
        self.search_service = search_service
        # Initialize OpenAI client pointing to local Ollama instance
        self.client = AsyncOpenAI(
            base_url=OLLAMA_BASE_URL,
            api_key="ollama"  # Required placeholder
        )

    async def answer_question(self, question: str) -> QAResponse:
        # Step 1: Retrieval (Agent decides to search)
        docs = await self.search_service.search(question)
        
        if not docs:
            return QAResponse(
                answer="No relevant documents found in the database.", 
                sources=[], 
                reasoning_trace="Search step returned 0 results."
            )

        # Step 2: Context Construction
        context_str = "\n".join([f"- {d['text']}" for d in docs])

        # Step 3: Agentic Execution (Try LLM -> Fallback if Fail)
        try:
            # Chain-of-Thought Prompt Design
            response = await self.client.chat.completions.create(
                model=OLLAMA_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI assistant. Answer the user's question using ONLY the retrieved context.\n"
                            "Think step-by-step before answering.\n"
                            "Format your response as:\n"
                            "Reasoning: [Your thought process]\n"
                            "Answer: [Your final answer]"
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context_str}\n\nQuestion: {question}"
                    }
                ],
                temperature=0.1,
                max_tokens=500
            )

            # Step 4: Output Parsing
            raw_content = response.choices[0].message.content
            
            reasoning = "Integrated in answer"
            answer = raw_content
            
            # Simple heuristic to separate Reasoning from Answer
            if "Answer:" in raw_content:
                parts = raw_content.split("Answer:")
                if len(parts) > 1:
                    reasoning = parts[0].replace("Reasoning:", "").strip()
                    answer = parts[1].strip()

            return QAResponse(answer=answer, sources=docs, reasoning_trace=reasoning)

        except Exception as e:
            # --- FAILURE HANDLING STRATEGY ---
            # If LLM crashes (CUDA error, timeout), do NOT return 500.
            # Fall back to returning the raw search results (Graceful Degradation).
            logger.error(f"LLM Inference Failed: {e}")
            
            fallback_msg = (
                "**Note:** The AI model is currently unavailable. "
                "Here is the most relevant information found in your documents:"
            )
            
            # Return the top document text as the answer
            return QAResponse(
                answer=f"{fallback_msg}\n\n{docs[0]['text']}",
                sources=docs,
                reasoning_trace=f"SYSTEM ERROR: {str(e)}. Switched to Heuristic Fallback."
            )

# --- 5. API ENDPOINTS & WIRING ---
app = FastAPI(title="AI RAG Service (Ollama + ES)")

# Dependency Injection
search_svc = SearchService()
agent_svc = AgentService(search_svc)

@app.on_event("startup")
async def startup_event():
    """Initialize DB connection on startup."""
    await search_svc.initialize_index()

@app.post("/documents", status_code=201)
async def ingest_document(doc: DocumentInput):
    """Ingest a document into the Knowledge Base."""
    try:
        await search_svc.index_document(doc)
        return {"status": "success", "id": doc.id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
async def search_documents(query: str):
    """Direct access to search engine (Debugging/Transparency)."""
    return await search_svc.search(query)

@app.post("/qa", response_model=QAResponse)
async def answer_question(payload: QAQuery):
    """
    Main Agent Endpoint:
    1. Search Documents
    2. Construct Context
    3. Generate Answer (with Reasoning)
    4. Fallback if LLM fails
    """
    return await agent_svc.answer_question(payload.question)