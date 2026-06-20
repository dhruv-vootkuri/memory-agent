# Memory Agent

A conversational agent with persistent, cross-session memory using hybrid search
(vector similarity + BM25). Built as the Day 3 lab for the Chiron AI Engineering
onboarding program.

## How It Works

- `db.py` — SQLite + FTS5 (porter tokenizer) persistence layer. `hybrid_search`
  combines cosine similarity over stored embeddings (70% weight) with BM25
  full-text ranking (30% weight), each min-max normalized before fusion.
- `embeddings.py` — local embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`,
  384 dimensions). No API key required.
- `tools.py` — `memory_search` / `memory_save` Gemini function declarations + executor.
- `agent.py` — per-session chat loop (`google-genai`'s `Chat` API) that lets Gemini
  call the memory tools autonomously.
- `main.py` — FastAPI app: `/chat`, `/chat/reset`, `/health`.

## Setup

```bash
uv sync
cp .env.example .env   # fill in GOOGLE_API_KEY
```

`GOOGLE_API_KEY` — free tier at https://aistudio.google.com/apikey. The DB and
embedding layers work with no API key at all.

## Run Locally

```bash
uv run uvicorn main:app --reload --port 8000
```

```bash
# Conversation 1 -- establish memories
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "message": "Hi! I prefer Python over TypeScript, and I work at Acme Corp.", "session_id": "s1"}'

# Conversation 2 -- new session, agent should recall via memory search
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "message": "What do you know about me?", "session_id": "s2"}'
```

## Deploy

```bash
railway login
railway init
railway variables set GOOGLE_API_KEY=your-key
railway variables set DB_PATH=/data/memory.db
railway up
```

Mount a persistent volume for `DB_PATH` so memories survive restarts.
