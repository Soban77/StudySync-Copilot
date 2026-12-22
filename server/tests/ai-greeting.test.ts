import assert from "node:assert/strict";
import test from "node:test";
import { MessageType } from "@prisma/client";
import { replyMessageType } from "../src/routes/ai";

test("social acknowledgement replies are persisted and broadcast as chat, while ordinary AI answers stay RAG", () => {
  assert.equal(
    replyMessageType(MessageType.RAG, { type: "token", intent: "social_ack", message_type: "CHAT" }),
    MessageType.CHAT,
  );
  assert.equal(
    replyMessageType(MessageType.RAG, { type: "token", intent: "new_topic_query", message_type: "CHAT" }),
    MessageType.RAG,
  );
  assert.equal(
    replyMessageType(MessageType.RAG, { type: "token", intent: "social_ack", message_type: "RAG" }),
    MessageType.RAG,
  );
});
