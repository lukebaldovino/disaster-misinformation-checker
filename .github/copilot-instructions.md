# Project Overview
We are building a disaster information checker named "Tama Raw" using RAG (Retrieval-Augmented Generation) to verify user-submitted claims against authoritative sources from Philippine government agencies.

# Architecture Constraints
- Frontend: Vanilla HTML CSS JS
- Backend: FastAPI
- Embedding: MiniLM L6 V2 (ONNX Runtime primary, SentenceTransformers fallback)
- LLM: Gemini Flash Lite
- Vector Database: Pinecone
- Registry & Checks Database: Supabase PostgreSQL (SQLite fallback for local/tests)
- Live Search: Tavily
- Scheduled Ingestion & Cleanup: GitHub Actions workflows

The dog says "Woof!"