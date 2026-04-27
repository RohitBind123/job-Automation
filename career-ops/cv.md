# Rohit Bind

**Contact:** +91-8542839557 | rohitbind013@gmail.com | [LinkedIn](https://www.linkedin.com/in/rohit-bind-b625a0249) | [GitHub](https://github.com/RohitBind123)

---

## Education

**BITS Pilani, Pilani Campus** — Pilani, India
B.E. Manufacturing Engineering | Aug 2021 – May 2025

---

## Technical Skills

**Languages:** Python, C, C++, SQL, HTML/CSS

**AI/ML:** PyTorch, HuggingFace, LangChain, LangGraph, Pydantic-AI, CrewAI, RAG, Fine-tuning (LoRA)

**Databases:** ChromaDB, Weaviate, Neo4j, Pinecone, FAISS, MongoDB, PostgreSQL (Neon), Redis

**Cloud & DevOps:** AWS, Google Cloud Platform (GCP), Docker, Git

**Tools:** FastAPI, Streamlit, Langsmith, Langserve, FastMCP, Claude Code, Cursor

---

## Experience

### Swarmlens — Remote
**Gen AI Founding Engineer** | Dec 2025 – Mar 2026

- Engineered multi-round ReAct agent loop (UNDERSTAND→ACT→OBSERVE→SYNTHESIZE) with 13 custom function tools + Google Search grounding for production AI chat.
- Implemented Redis cache-aside layer achieving 326× speedup on tool lookups (12,474ms → 38ms); fail-open design ensures Redis failure falls through to DB transparently.
- Built 3-tier LLM fallback chain (grounded preview → stable Flash → clean generic) with 15s asyncio timeout and db.rollback() to recover from partial transaction states.
- Designed per-turn observability timing dict persisted to JSONB (8 metrics per message); enabled SQL P95 latency analytics across production conversations.
- Reduced system prompt 68% (4,200 → 1,339 tokens) via XML-tag restructuring; eliminated 5,922ms follow-up API call via inline extraction from model response.
- Cut end-to-end response latency 80% (70s → 14s) by tuning MAX_FUNCTION_ROUNDS 5→3 (46% cut alone), caching enriched search results, and enriching search returns to reduce round-trips.
- Shipped 7-event SSE streaming schema with atomic Redis credit reservation (INCR/SADD idempotent refunds) and GraphRAG context injection via Google Cloud Spanner Graph.

### Satsure.co — Bangalore, India
**AI Engineer Intern** | Jun 2025 – Nov 2025

- Designed multi-stage re-ranking (BM25 + Vector + RRF + Cross-Encoder), raising top-k precision 24%.
- Vectorized 400K+ records; launched GPU Weaviate cluster, reducing query latency from hours to minutes.
- Implemented snippet ranking preventing context overflow, cutting LLM token costs 40%.
- Integrated CrewAI multi-agent pipeline, enabling 3x faster multi-hop query resolution.

### Vending Brothers — Remote
**Data Analyst Intern** | Jun 2024 – Aug 2024

- Analyzed purchase patterns of 210 vending machines, cutting refill trips by 20%.
- Identified product demand across 50 locations, increasing sales by 12% and improving profit margins.

### Indian Oil Corporation Limited (IOCL) — Panipat, Haryana
**Operations Management Intern** | May 2023 – Jul 2023

- Conducted CFD modeling using FVM, reducing power usage and drag while improving efficiency by 3%.
- Predicted pump defects using SCADA analytics, reducing unplanned downtime across refinery operations.

---

## Projects

**AI Travel Planner Agent** | Neo4j, Pinecone, Streamlit, Groq LLM | Oct 2025
- Built dual-database architecture merging graph and vector search, improving retrieval accuracy by 35%.
- Deployed travel chatbot processing relationship queries 40% faster than pure vector search.

**DeepSeek OCR Fine-tuning** | LoRA, Unsloth, Vision-LLM, 4-bit Quantization | Nov 2025
- Fine-tuned DeepSeek-OCR vision model using LoRA achieving 23% character error reduction.
- Deployed 4-bit quantization reducing model size 75% while maintaining inference accuracy.

