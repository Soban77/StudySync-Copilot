CREATE TYPE "MessageType" AS ENUM ('CHAT', 'PROMPT', 'RAG');

ALTER TABLE "Message"
ADD COLUMN "message_type" "MessageType" NOT NULL DEFAULT 'CHAT';
