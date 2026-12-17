import assert from "node:assert/strict";
import test from "node:test";
import { MessageRole, MessageType } from "@prisma/client";
import { prisma } from "../src/db";
import { createRoomMessage } from "../src/services/rooms";

test("RAG and supplementary page anchors are forwarded into persisted message metadata", async () => {
  const saved: Array<Record<string, unknown>> = [];
  const originalCreate = prisma.message.create;
  prisma.message.create = async (args) => {
    saved.push(args.data as unknown as Record<string, unknown>);
    return {
      id: `message-${saved.length}`,
      ...args.data,
      user: null,
    } as never;
  };

  const anchors = [{
    anchor_id: "doc-a:3",
    document_id: "doc-a",
    filename: "lecture.pdf",
    page: 3,
    total_pages: 12,
    section: "Critical Sections",
    snippet: "A critical section protects shared state.",
  }];
  try {
    for (const messageType of [MessageType.RAG, MessageType.SUPPLEMENTARY_EXPLANATION]) {
      await createRoomMessage({
        roomId: "room-a",
        userId: "student-a",
        role: MessageRole.ASSISTANT,
        messageType,
        content: "Course response",
        questionTurnId: "turn-a",
        metadata: {
          questionTurnId: "turn-a",
          sources: anchors,
          anchors,
          sourceStatus: "course_context",
        },
      });
    }
    assert.equal(saved.length, 2);
    for (const message of saved) {
      assert.equal(message.questionTurnId, "turn-a");
      assert.deepEqual((message.metadata as Record<string, unknown>).anchors, anchors);
      assert.deepEqual((message.metadata as Record<string, unknown>).sources, anchors);
    }
  } finally {
    prisma.message.create = originalCreate;
  }
});
