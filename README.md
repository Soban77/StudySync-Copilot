# StudySpace

StudySpace is a collaborative study app for rooms, course documents, and AI-supported learning. It combines live room chat with document-grounded answers, supplementary explanations, participant-specific understanding checks, and opt-in quizzes.

## Architecture

- **Client (`client/`)** — React, TypeScript, and Vite. It renders room chat, course files, answer citations, understanding-check attribution, and quiz controls.
- **Application server (`server/`)** — Node.js, Express, TypeScript, Prisma, PostgreSQL, Redis, and Socket.IO. It handles authentication, room membership, message persistence, uploads, quiz sessions, and relays AI-service events.
- **AI service (`ai-service/`)** — Python 3.11, FastAPI, LangChain, Chroma, Gemini embeddings, and Groq models. It indexes uploaded documents, retrieves course passages, generates answers and explanations, and manages understanding-check state.
- **Persistence** — PostgreSQL stores users, rooms, messages and metadata, documents, understanding-check state, and quiz sessions/reviews. Chroma stores document vectors separately under `ai-service/chroma_data/` by default. Redis is used for API rate limiting and room presence. PostgreSQL and Redis run as separate local Docker Compose services.

Learners join rooms to study together, upload course PDFs, and ask the Copilot questions grounded in those documents. Room messages and citations are saved for later review. Understanding checks are scoped to a learner and room; quiz attempts, answers, scores, and review feedback persist as that learner's quiz session rather than as shared room messages. Learners can revisit completed or exited attempts through quiz review.

## Learning and retrieval features

- Hybrid retrieval combines dense vector and BM25 lexical rankings with reciprocal-rank fusion (70% dense, 30% BM25). Relevance gates stop unrelated questions from receiving course-grounded explanations or understanding checks.
- Retrieved document metadata is used to create deterministic, deduplicated page and section anchors. The client displays these anchors and they persist in message metadata.
- Supplementary explanations use a concise-first format: a brief takeaway followed by a concrete example. They remain separate from the PDF-grounded answer.
- Understanding checks carry a `questionTurnId` and are isolated by participant. Peer answers can receive feedback without mutating the check owner’s pending state or retries.
- Follow-up quizzes offer one to three questions. Quiz generation uses a bounded Groq output-token budget and retries once with a smaller budget after a rate limit. Whole-document quizzes use indexed document coverage and can also be requested directly.
- Upload and answer-stream failures have compensation paths: failed document metadata writes trigger best-effort Chroma vector deletion, and interrupted answer streams remove unanswered user turns without recording them as AI conversation memory.

### Turn routing order

After participant-scoped `PendingCheck` hydration, `intent_classifier.py` is the primary single-shot, schema-locked LLM router. It receives only the current message, the active-check flag and question (when open, scoped to `(roomId, participantId)`), and up to three recent typed explanation turns: `rag_answer`, `supplementary_context`, or `hint`. Greetings, quiz-review summaries, out-of-context (OOC) stubs, and PDF chunks are excluded. `intent_router.py` runs strictly as fallback when classification is disabled, in its 30-second cooldown, or after classifier failure/timeout. Ordinary concessions fall back to the non-mutating `hint_request`; an explicit answer request or give-up cue can become `reveal_answer` only while the caller owns an active check.

The classifier prompt routes explicit definitions such as “what is *term*?” and “define *term*” to `new_query`, including after a hint or resolved check. `rag.py` (`stream_answer`) consumes the classifier’s route and `search_topic`. Deterministic policy allows attempt mutation only for `(has_active_check=True, intent="check_answer")`. Owner-gated `reveal_answer` directly answers from the active check's stored course context, closes the check as `revealed`, and does not consume an attempt; Python remaps a non-owner reveal to `new_query` when it names a topic, or clarification when it does not. OOC/review stubs are rejected as explanation text; `standalone_clarification` requires both no active check and no prior substantive explanation. The server no longer emits the “Clarification provided.” placeholder when clarification context is missing.

Explicit whole-document requests (for example, “generate a quiz for the whole PDF”) use the separate `generate_quiz` intent and bypass single-query relevance gating. The AI service reads attached document IDs and filenames from PostgreSQL, then reads matching `document_id` chunks in the room's Chroma collection. It samples page/section records round-robin across documents, capped at 80 records and by `ROOM_QUIZ_CONTEXT_MAX_CHARS` (default 24,000). Generated questions receive deterministic `source_doc_id` and `page_anchor` fields from sampled passages; the server persists those fields with the quiz attempt and the client shows them in the quiz and review. An empty room gets a clear upload-a-PDF response; attached documents with no indexed passages get an indexing response. This branch does not grade, close, or increment an active `PendingCheck`. Ordinary topic/follow-up quiz offers continue through their existing flows.

For a demo, compare the same explicit answer request from the check owner and a second room participant: only the owner should receive the direct check answer, while the other participant's request is remapped and leaves the owner's check untouched. Then ask “what is *term*?” after a hint or resolved check to demonstrate that a definition starts a fresh PDF-grounded query.

For a local/offline environment where outbound Groq access is blocked, set `INTENT_CLASSIFIER_ENABLED=false` in `ai-service/.env` and restart the service. The production default remains enabled. The AI-service test environment uses Chroma 0.5.23; if an existing collection has an empty `{}` configuration, inspect it with `ai-service/scripts/repair_chroma_collection_config.py` (dry-run by default). Applying the repair creates and verifies a full persist-directory backup before setting the compatible collection configuration; it does not delete or recreate vectors.

## LLM usage and admin dashboard

Instrumented model calls are written to PostgreSQL's append-only `llm_usage_events` ledger. Events include room, participant, turn, stage, provider/model, pricing version, status, token counts, and estimated USD cost. A unique `call_id` makes retry/reconnect writes idempotent. A PostgreSQL trigger rejects updates and deletes. Provider usage is preferred; when it is absent (including streams where the provider integration cannot return usage), token counts are estimated and `is_estimated` is set. Stage caps are configurable through `LLM_STAGE_TOKEN_CAPS` in the AI-service environment.

Set `ADMIN_EMAILS` in `server/.env` to a comma-separated list of administrator account emails. The server normalizes and checks the authenticated account email; the allowlist and pricing configuration are not included in client bundles. Allowlisted users see the room-header **Token Usage** button and `/admin/usage` dashboard. Usage endpoints are admin-only:

- `GET /api/admin/usage/summary` — overall token/cost totals plus stage and model breakdowns.
- `GET /api/admin/usage/rooms` — room-level rollups.
- `GET /api/rooms/:roomId/usage` — a room-scoped breakdown.

Dashboard USD values are estimates based on the versioned AI-service pricing map. Each event retains the pricing version used when it was recorded.

## Prisma migrations and drift checks

Use checked-in migrations for migration-managed databases. `PendingCheck` mirrors the existing table, including its composite `(roomId, participantId)` key and no unverified foreign keys. Its baseline migration uses `CREATE TABLE IF NOT EXISTS`, so an existing table is left intact while a fresh database gets the table. Apply migrations with `npm run db:deploy` and verify with `npx prisma migrate status --schema server/prisma/schema.prisma`. Use `prisma migrate diff` to investigate schema drift. Do not use `migrate reset` on a database containing data that must be preserved.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'#ffffff','primaryColor':'#f6f8ff','primaryTextColor':'#1f2937','primaryBorderColor':'#64748b','lineColor':'#475569','fontFamily':'Arial'}}}%%
flowchart TD
    A[Authenticated ask or ask-stream] --> B[Hydrate PendingCheck by roomId and participantId]
    B --> C[Filter input: current message, active-check flag/question,<br/>up to 3 typed turns: rag_answer, supplementary_context, hint<br/>Exclude greetings, quiz reviews, OOC stubs, PDF chunks]
    C --> D[intent_classifier.py<br/>Primary single-shot schema-locked LLM]
    D -->|Valid classification| E{Classified intent}
    D -->|Disabled, 30s cooldown, failure, timeout| F[intent_router.py fallback<br/>Ordinary concessions become non-mutating hint_request]
    F --> E
    E --> G{Deterministic state policy}
    G -->|check_answer| H{Owner has active check?}
    G -->|reveal_answer| RA{Caller owns active check<br/>for roomId + participantId?}
    G -->|understood| J[acknowledged_understood<br/>Resolve active check without retry; offer quiz<br/>Without active check, reply positively]
    G -->|detail / concession| L{Active check or prior explanation?}
    G -->|retrieval| R[new_query / override_check<br/>New-query retrieval route]
    G -->|social / topic quiz| M[greeting / social_ack response<br/>or existing topic/follow-up quiz flow]
    G -->|generate_quiz| DQ[Read attached room document metadata<br/>and matching Chroma document_id chunks]
    DQ --> EG{Attached PDFs exist?}
    EG -->|no| UP[Clear upload-a-PDF response<br/>No OOC refusal; no citations]
    EG -->|yes| IG{Indexed passages ready?}
    IG -->|no| WAIT[Clear indexing response<br/>No OOC refusal]
    IG -->|yes| CS[Round-robin page sampling<br/>All PDFs; max 80 pages<br/>Configured character budget]
    CS --> QG[Generate grounded 10-question quiz<br/>Attach deterministic source_doc_id<br/>and page_anchor per question]
    QG --> OF[Publish requested quiz offer<br/>PendingCheck remains unchanged]
    H -->|active| I[Grade and persist attempt<br/>Only active-check check_answer mutates attempts_used]
    H -->|no active| R
    RA -->|owner active| RB[Direct answer from stored course context<br/>Close as revealed; attempts unchanged]
    RA -->|not owner, topic named| R
    RA -->|not owner, vague| L
    L -->|context exists| K[request_extra_detail / check_concession<br/>Use stored explanation; no grading or retrieval]
    L -->|no context| N[standalone_clarification<br/>Only with no pending check and no prior explanation]
    R --> Q[Use classifier search_topic or current message]
    Q --> S[Query rewrite after routing; scoped hybrid retrieval]
    S --> T[Metadata/page/code/neighbor scope and dense + lexical RRF]
    T --> U{Evidence/relevance gate}
    U -->|Grounded| V[Answer with deterministic PDF anchors]
    U -->|Thin evidence| W[Domain-scoped supplementary<br/>No PDF anchors; reject OOC/review stubs]
    U -->|No relevant evidence| X[Zero-citation out-of-context response]
```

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

   Set a private `JWT_SECRET` and `AI_SERVICE_API_KEY` in `server/.env`. Set the same `AI_SERVICE_API_KEY`, plus `GEMINI_API_KEY` and `GROQ_API_KEY`, in `ai-service/.env`. Keep the database URL consistent between both files. The example URLs target the included local PostgreSQL and Redis services. To enable admin usage views, set the intended account emails in the server's comma-separated `ADMIN_EMAILS`; leave it blank if no admin dashboard access is needed.

3. Generate the Prisma client and apply checked-in migrations:

   ```sh
   npm run db:generate
   npm run db:deploy
   npx prisma migrate status --schema server/prisma/schema.prisma
   ```

   This setup uses migration history; avoid `db push` here. Never run `migrate reset` against a database whose data must be retained.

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
