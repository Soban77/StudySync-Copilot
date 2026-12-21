import assert from "node:assert/strict";
import test from "node:test";
import { MessageRole, MessageType } from "@prisma/client";
import { prisma } from "../src/db";
import { createRoomMessage } from "../src/services/rooms";
import { persistUnderstandingResult } from "../src/routes/ai";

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

test("hint persistence uses supplementary content without a fabricated attempt badge", async () => {
  const saved: Array<Record<string, unknown>> = [];
  const originalCreate = prisma.message.create;
  prisma.message.create = async (args) => {
    saved.push(args.data as unknown as Record<string, unknown>);
    return {
      id: `hint-${saved.length}`,
      ...args.data,
      user: null,
    } as never;
  };
  try {
    await persistUnderstandingResult("room-a", "student-a", "dont know, how?", {
      action: "hint_request",
      question_turn_id: "turn-a",
      attempt_count: 0,
      attempts_remaining: 3,
      cross_question: "Why does reduction combine local sums?",
      private_answer: "Each thread accumulates locally, then the runtime combines partial sums.",
    }, "fallback-turn");
    assert.equal(saved.length, 2);
    assert.match(String(saved[0].content), /hint request/i);
    assert.doesNotMatch(String(saved[0].content), /attempt 1\/3/);
    assert.equal(saved[0].questionTurnId, "turn-a");
    assert.equal((saved[0].metadata as Record<string, unknown>).attemptCount, 0);
    assert.equal((saved[0].metadata as Record<string, unknown>).attemptsRemaining, 3);
    assert.equal(saved[1].messageType, MessageType.SUPPLEMENTARY_EXPLANATION);
    assert.match(String(saved[1].content), /runtime combines partial sums/);
    assert.match(String(saved[1].content), /Why does reduction combine local sums/);
    assert.equal(saved[1].questionTurnId, "turn-a");
  } finally {
    prisma.message.create = originalCreate;
  }
});

test("revealed check answer is persisted against its turn without an attempt badge", async () => {
  const saved: Array<Record<string, unknown>> = [];
  const originalCreate = prisma.message.create;
  prisma.message.create = async (args) => {
    saved.push(args.data as unknown as Record<string, unknown>);
    return { id: `reveal-${saved.length}`, ...args.data, user: null } as never;
  };
  try {
    await persistUnderstandingResult("room-a", "owner-a", "I give up, tell me the answer", {
      action: "reveal_answer",
      status: "revealed",
      question_turn_id: "turn-owner",
      attempt_count: 0,
      attempts_remaining: 0,
      cross_question: "Why does reduction combine local sums?",
      private_answer: "The runtime combines each thread's private partial sum after the loop.",
    }, "fallback-turn");
    assert.equal(saved.length, 2);
    assert.match(String(saved[0].content), /reveal answer/i);
    assert.doesNotMatch(String(saved[0].content), /attempt 1\/3|tries remaining/i);
    assert.equal(saved[0].questionTurnId, "turn-owner");
    assert.equal((saved[0].metadata as Record<string, unknown>).status, "revealed");
    assert.equal((saved[0].metadata as Record<string, unknown>).attemptCount, 0);
    assert.equal(saved[1].questionTurnId, "turn-owner");
    assert.match(String(saved[1].content), /runtime combines each thread's private partial sum/);
    assert.equal((saved[1].metadata as Record<string, unknown>).stage, "reveal_answer");
    assert.equal((saved[1].metadata as Record<string, unknown>).status, "revealed");
  } finally {
    prisma.message.create = originalCreate;
  }
});

test("missing clarification context never persists the misleading placeholder", async () => {
  const saved: Array<Record<string, unknown>> = [];
  const originalCreate = prisma.message.create;
  prisma.message.create = async (args) => {
    saved.push(args.data as unknown as Record<string, unknown>);
    return {
      id: `clarification-${saved.length}`,
      ...args.data,
      user: null,
    } as never;
  };
  try {
    await persistUnderstandingResult("room-a", "student-a", "the above concept?", {
      action: "clarification",
      private_answer: "I don't have a usable course explanation from the current turn to elaborate on.",
      question_turn_id: "turn-a",
      attempt_count: 0,
      attempts_remaining: 3,
      cross_question: null,
    }, "fallback-turn");
    assert.equal(saved.some((message) => String(message.content).includes("Clarification provided.")), false);
    assert.equal(saved.some((message) => message.messageType === MessageType.SUPPLEMENTARY_EXPLANATION), true);
  } finally {
    prisma.message.create = originalCreate;
  }
});
