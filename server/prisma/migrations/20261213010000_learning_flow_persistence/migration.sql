ALTER TYPE "MessageType" ADD VALUE 'SUPPLEMENTARY_EXPLANATION';
ALTER TYPE "MessageType" ADD VALUE 'UNDERSTANDING_CHECK';
ALTER TYPE "MessageType" ADD VALUE 'QUIZ_REVIEW';

ALTER TABLE "Message"
    ADD COLUMN "questionTurnId" TEXT,
    ADD COLUMN "metadata" JSONB;

CREATE INDEX "Message_roomId_questionTurnId_createdAt_idx"
    ON "Message"("roomId", "questionTurnId", "createdAt");

ALTER TABLE "quiz_attempts"
    ADD COLUMN "questionTurnId" TEXT;

CREATE INDEX "quiz_attempts_roomId_questionTurnId_status_idx"
    ON "quiz_attempts"("roomId", "questionTurnId", "status");
