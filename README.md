# StudySpace

StudySpace is a collaborative study app for rooms, course documents, and AI-supported learning. It combines live room chat with document-grounded answers, supplementary explanations, participant-specific understanding checks, and opt-in quizzes.

## Architecture

- **Client (`client/`)** — React, TypeScript, and Vite. It renders room chat, course files, answer citations, understanding-check attribution, and quiz controls.
- **Application server (`server/`)** — Node.js, Express, TypeScript, Prisma, PostgreSQL, Redis, and Socket.IO. It handles authentication, room membership, message persistence, uploads, quiz sessions, and relays AI-service events.
- **AI service (`ai-service/`)** — Python 3.11, FastAPI, LangChain, Chroma, Gemini embeddings, and Groq models. It indexes uploaded documents, retrieves course passages, generates answers and explanations, and manages understanding-check state.
- **Persistence** — PostgreSQL stores users, rooms, messages and metadata, documents, understanding-check state, and quiz sessions/reviews. Chroma stores document vectors separately under `ai-service/chroma_data/` by default. Redis is used for API rate limiting and room presence. PostgreSQL and Redis run as separate local Docker Compose services.

## Learning and retrieval features

- Hybrid retrieval combines dense vector and BM25 lexical rankings with reciprocal-rank fusion (70% dense, 30% BM25). Relevance gates stop unrelated questions from receiving course-grounded explanations or understanding checks.
- Retrieved document metadata is used to create deterministic, deduplicated page and section anchors. The client displays these anchors and they persist in message metadata.
- Supplementary explanations use a concise-first format: a brief takeaway followed by a concrete example. They remain separate from the PDF-grounded answer.
- Understanding checks carry a `questionTurnId` and are isolated by participant. Peer answers can receive feedback without mutating the check owner’s pending state or retries.
- Follow-up quizzes offer one to three questions. Quiz generation uses a bounded Groq output-token budget and retries once with a smaller budget after a rate limit. Whole-document quizzes use indexed document coverage and can also be requested directly.
- Upload and answer-stream failures have compensation paths: failed document metadata writes trigger best-effort Chroma vector deletion, and interrupted answer streams remove unanswered user turns without recording them as AI conversation memory.

## Requirements

- Node.js 20 or newer and npm
- Python 3.11 (the pinned Chroma 0.5 Windows dependency stack includes a prebuilt `chroma-hnswlib` wheel for this version; see `ai-service/.python-version`)
- Docker with Docker Compose, or PostgreSQL 15+ and Redis 7+ running separately
- Gemini and Groq API keys

## Local setup

Run commands from the repository root unless a step says otherwise.

1. Install the JavaScript workspace packages and start PostgreSQL and Redis:

   ```sh
   npm ci
   docker compose up -d postgres redis
   ```

2. Create local environment files from the templates and fill in secrets:

   **PowerShell**

   ```powershell
   Copy-Item .env.example server/.env
   Copy-Item ai-service/.env.example ai-service/.env
   ```

   **macOS/Linux**

   ```sh
   cp .env.example server/.env
   cp ai-service/.env.example ai-service/.env
   ```

   Set a private `JWT_SECRET` and `AI_SERVICE_API_KEY` in `server/.env`. Set the same `AI_SERVICE_API_KEY`, plus `GEMINI_API_KEY` and `GROQ_API_KEY`, in `ai-service/.env`. Keep the database URL consistent between both files. The example URLs target the included local PostgreSQL and Redis services.

3. Generate the Prisma client and create/update the development schema:

   ```sh
   npm run db:generate
   npm run db:push
   ```

4. Create the AI-service environment, install binary wheels, and start FastAPI. Python 3.11 is required for the pinned Chroma Windows wheels; this avoids building `chroma-hnswlib` from source.

   **PowerShell**

   ```powershell
   cd ai-service
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --only-binary=:all: -r requirements.txt
   uvicorn app.main:app --reload --port 8000
   ```

   **macOS/Linux**

   ```sh
   cd ai-service
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --only-binary=:all: -r requirements.txt
   uvicorn app.main:app --reload --port 8000
   ```

   Chroma’s local vector data is stored separately from PostgreSQL in `ai-service/chroma_data/` unless `CHROMA_DIRECTORY` is overridden. PostgreSQL stores document metadata and uploaded content.

5. In another terminal at the repository root, start the API and client together:

   ```sh
   npm run dev
   ```

   The API defaults to port 4000 and Vite to port 5173. Alternatively, start them separately with `npm run dev -w server` and `npm run dev -w client`.

## Tests and typechecks

```powershell
ai-service\.venv\Scripts\python.exe -m pytest ai-service
npm test -w server
npm run typecheck -w server
npm run typecheck -w client
```

On Windows, if the checkout path is long enough to trigger an ONNX Runtime DLL path error, run the AI tests from a temporary short drive mapping:

```powershell
subst S: (Get-Location).Path
Push-Location S:\ai-service
.\.venv\Scripts\python.exe -m pytest -q
Pop-Location
subst S: /d
```

The client currently provides a typecheck/build script rather than a separate test script. The root `.gitignore` excludes local environment files, virtual environments, dependencies, Chroma data, uploaded files, databases, build output, caches, and common OS/editor files while allowing `.env.example` templates.

## Environment templates

- `.env.example` configures the server.
- `ai-service/.env.example` configures the AI service and its model/retrieval options.
- The client defaults to `http://localhost:4000`; use `client/.env.local` to override `VITE_API_URL` or `VITE_SOCKET_URL`.

Never commit real `.env` files, API keys, local databases, or generated vector data.
