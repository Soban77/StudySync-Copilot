CREATE TYPE "llm_usage_stage" AS ENUM (
    'router', 'fallback', 'query_rewriter', 'answer', 'grader', 'quiz_gen', 'repair'
);

CREATE TYPE "llm_usage_status" AS ENUM (
    'ok', 'repair_retry', 'timeout', 'schema_error', 'aborted'
);

CREATE TABLE "llm_usage_events" (
    "id" UUID NOT NULL,
    "room_id" TEXT NOT NULL,
    "participant_id" TEXT,
    "turn_id" TEXT,
    "call_id" TEXT NOT NULL,
    "stage" "llm_usage_stage" NOT NULL,
    "provider" TEXT NOT NULL,
    "model" TEXT NOT NULL,
    "pricing_version" TEXT,
    "status" "llm_usage_status" NOT NULL,
    "input_tokens" INTEGER NOT NULL CHECK ("input_tokens" >= 0),
    "output_tokens" INTEGER NOT NULL CHECK ("output_tokens" >= 0),
    "cached_tokens" INTEGER NOT NULL CHECK ("cached_tokens" >= 0),
    "reasoning_tokens" INTEGER NOT NULL CHECK ("reasoning_tokens" >= 0),
    "provider_cost_usd" NUMERIC(12,6),
    "estimated_cost_usd" NUMERIC(12,6) NOT NULL CHECK ("estimated_cost_usd" >= 0),
    "is_estimated" BOOLEAN NOT NULL,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "llm_usage_events_pkey" PRIMARY KEY ("id"),
    CONSTRAINT "llm_usage_events_call_id_key" UNIQUE ("call_id")
);

CREATE INDEX "llm_usage_events_room_id_stage_created_at_idx"
    ON "llm_usage_events"("room_id", "stage", "created_at");
CREATE INDEX "llm_usage_events_created_at_idx"
    ON "llm_usage_events"("created_at");

CREATE FUNCTION "reject_llm_usage_event_mutation"() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'llm_usage_events is append-only';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER "llm_usage_events_append_only"
    BEFORE UPDATE OR DELETE ON "llm_usage_events"
    FOR EACH ROW EXECUTE FUNCTION "reject_llm_usage_event_mutation"();
