ALTER TYPE "MessageType" ADD VALUE 'QUIZ';

CREATE TYPE "QuizMode" AS ENUM ('FOLLOWUP', 'GENERAL');
CREATE TYPE "QuizAttemptStatus" AS ENUM (
    'OFFERED',
    'IN_PROGRESS',
    'COMPLETED',
    'EXITED_EARLY',
    'DECLINED'
);

CREATE TABLE "quiz_attempts" (
    "attemptId" TEXT NOT NULL,
    "quizId" TEXT NOT NULL,
    "roomId" TEXT NOT NULL,
    "participantId" TEXT NOT NULL,
    "mode" "QuizMode" NOT NULL,
    "difficulty" TEXT,
    "status" "QuizAttemptStatus" NOT NULL DEFAULT 'OFFERED',
    "attemptedCount" INTEGER NOT NULL DEFAULT 0,
    "totalQuestions" INTEGER NOT NULL,
    "correctCount" INTEGER NOT NULL DEFAULT 0,
    "scorePct" DOUBLE PRECISION,
    "questions" JSONB NOT NULL,
    "answers" JSONB NOT NULL DEFAULT '[]',
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    CONSTRAINT "quiz_attempts_pkey" PRIMARY KEY ("attemptId"),
    CONSTRAINT "quiz_attempts_roomId_fkey" FOREIGN KEY ("roomId")
        REFERENCES "Room"("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "quiz_attempts_participantId_fkey" FOREIGN KEY ("participantId")
        REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE UNIQUE INDEX "quiz_attempts_attemptId_quizId_roomId_participantId_key"
    ON "quiz_attempts"("attemptId", "quizId", "roomId", "participantId");
CREATE INDEX "quiz_attempts_participantId_roomId_createdAt_idx"
    ON "quiz_attempts"("participantId", "roomId", "createdAt");

CREATE TABLE "QuizCoverage" (
    "id" TEXT NOT NULL,
    "roomId" TEXT NOT NULL,
    "participantId" TEXT NOT NULL,
    "documentId" TEXT NOT NULL,
    "coveredPages" JSONB NOT NULL DEFAULT '[]',
    "totalPages" INTEGER NOT NULL,
    "offeredAt" TIMESTAMP(3),
    "updatedAt" TIMESTAMP(3) NOT NULL,
    CONSTRAINT "QuizCoverage_pkey" PRIMARY KEY ("id"),
    CONSTRAINT "QuizCoverage_roomId_fkey" FOREIGN KEY ("roomId")
        REFERENCES "Room"("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "QuizCoverage_participantId_fkey" FOREIGN KEY ("participantId")
        REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT "QuizCoverage_documentId_fkey" FOREIGN KEY ("documentId")
        REFERENCES "Document"("id") ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE UNIQUE INDEX "QuizCoverage_roomId_participantId_documentId_key"
    ON "QuizCoverage"("roomId", "participantId", "documentId");
CREATE INDEX "QuizCoverage_roomId_participantId_idx"
    ON "QuizCoverage"("roomId", "participantId");

CREATE INDEX "Message_roomId_userId_message_type_createdAt_idx"
    ON "Message"("roomId", "userId", "message_type", "createdAt");
