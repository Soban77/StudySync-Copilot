-- PendingCheck already exists in deployed StudyCopilot databases. Keep this
-- migration safe for those databases while creating the table on fresh installs.
CREATE TABLE IF NOT EXISTS "PendingCheck" (
    "roomId" TEXT NOT NULL,
    "participantId" TEXT NOT NULL,
    "state" JSONB NOT NULL,
    "expiresAt" DOUBLE PRECISION NOT NULL,
    CONSTRAINT "PendingCheck_pkey" PRIMARY KEY ("roomId", "participantId")
);
