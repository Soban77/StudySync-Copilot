# AI-Powered Smart Study & Lecture Copilot

A collaborative study platform that helps learners work through lecture materials together. It combines persistent multi-user study rooms and live chat with retrieval-augmented generation (RAG), so AI answers can use uploaded course documents and cite their sources.

## Features

- Multi-user study rooms with live Socket.IO messaging and Redis-backed presence.
- Room administrators can invite existing users by email; invitations appear as real-time in-app notifications.
- Distinguishes regular chat, AI prompts, and document-grounded RAG responses.
- Upload and search PDF, TXT, and Markdown lecture materials; AI answers include document and page citations.
- Markdown rendering for study content and AI responses.
- JWT authentication and PostgreSQL persistence through Prisma.

## Tech stack

- **API:** Node.js, Express, TypeScript, Socket.IO, Redis
- **AI service:** Python, FastAPI, LangChain, Chroma, Google Gemini embeddings, and Groq (`openai/gpt-oss-120b`)
- **Data:** PostgreSQL and Prisma
- **Web client:** React, TypeScript, Vite, Tailwind CSS

## Requirements

- Node.js 20 or newer and npm
- Python 3.11 or newer
- Docker with Docker Compose, or separately running PostgreSQL 15+ and Redis 7+
- A Gemini API key (document embeddings) and a Groq API key (AI answers)

## Local setup

1. Clone the repository and enter the project directory:

   ```sh
   git clone <repository-url>
   cd AI-Powered_Smart_Study_And_Lecture_Copliot
   ```

2. Install the JavaScript workspace dependencies:

   ```sh
   npm ci
   ```

3. Start the local PostgreSQL and Redis services:

   ```sh
   docker compose up -d postgres redis
   ```

   The compose configuration creates a local `study_copilot` database and Redis instance on the default development ports.

4. Create the API environment file. The API reads its configuration from `server/.env`:

   **PowerShell**

   ```powershell
   Copy-Item .env.example server/.env
   ```

   **macOS/Linux**

   ```sh
   cp .env.example server/.env
   ```

   Edit `server/.env` and set a unique `JWT_SECRET` and a private `AI_SERVICE_API_KEY`. The example's database and Redis URLs match the included local compose services.

5. Create the AI service environment file:

   **PowerShell**

   ```powershell
   Copy-Item ai-service/.env.example ai-service/.env
   ```

   **macOS/Linux**

   ```sh
   cp ai-service/.env.example ai-service/.env
   ```

   Set `GEMINI_API_KEY` and `GROQ_API_KEY`. Set `DATABASE_URL` to a valid PostgreSQL URL, matching `server/.env`; the AI service reads room `PROMPT`/`RAG` messages to hydrate its bounded conversation-memory cache and fails at startup if the URL is missing or malformed. `RAG_MAX_DISTANCE` defaults to `0.70`; page-aware retrieval keeps between `RAG_MIN_CHUNKS` (default `1`) and `RAG_MAX_CHUNKS` (default `5`) chunks, favoring distinct evidence pages while pruning near-duplicates and distant distractors. `RAG_MAX_RELATIVE_L2_MARGIN` defaults to `0.095` and caps the allowed squared-L2 spread for ordinary secondary chunks; strongly supported secondary pages in multi-hop queries may use the wider lexical-evidence rule. The optional Qwen explainer uses the existing `GROQ_API_KEY` and Groq endpoint by default, with model `qwen/qwen3.8-27b`; set `QWEN_API_KEY` or `QWEN_BASE_URL` only to override them. `QWEN_EXPLANATION_ENABLED` defaults to `true`, `QWEN_TRIGGER_MODE` to `auto_or_explicit`, and `QWEN_EXPLAINER_TIMEOUT_SECONDS` to `45`. The lightweight difficulty judge also reuses Groq credentials and defaults to `llama-3.1-8b-instant` with a 5-second timeout; it only checks ambiguous follow-ups with retrieved context. No-context abstentions skip automatic explanations, while confusion/detail requests on partially covered topics can trigger one. When a supplementary explanation is generated, the service may add a conceptual check question and assess the participant's reply; pending checks expire after 15 minutes or two related turns and are cleared when the participant changes topics. Explanations and assessment feedback remain separate from the PDF-grounded answer.
   Set `AI_SERVICE_API_KEY` to exactly the same private value used in `server/.env`; it must be at least 16 characters long.

6. Prepare Prisma and the local database:

   ```sh
   npm run db:generate
   npm run db:push
   ```

7. Start the AI service in a separate terminal:

   ```sh
   cd ai-service
   python -m venv .venv
   ```

   Activate the virtual environment and install its dependencies:

   **PowerShell**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS/Linux**

   ```sh
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   Then, from `ai-service/`, start FastAPI:

   ```sh
   uvicorn app.main:app --reload --port 8000
   ```

8. Start the API and web client from the repository root in another terminal:

   ```sh
   npm run dev
   ```

   The client is served by Vite (by default on port 5173), and the API listens on port 4000.

## Environment variables

- The root `.env.example` is the template for `server/.env`.
- `ai-service/.env.example` is the template for `ai-service/.env`.
- The client defaults to `http://localhost:4000` for its API and socket connection. If overriding these values, use `client/.env.local` with `VITE_API_URL` and `VITE_SOCKET_URL`.
- Never commit real `.env` files or API keys. The `.gitignore` excludes environment files while allowing `.env.example` templates.

## Prisma migrations

The checked-in files under `server/prisma/migrations/` are schema history and should remain version-controlled. `npm run db:push` synchronizes a development database directly with the Prisma schema; use `npm run db:deploy` to apply checked-in migrations in a deployment environment.

## Project structure

- `client/` — React web client.
- `server/` — Express API, authentication, Prisma schema, and Socket.IO/Redis integration.
- `ai-service/` — FastAPI document ingestion and cited RAG answer generation.
