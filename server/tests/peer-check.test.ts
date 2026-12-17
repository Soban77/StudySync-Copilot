import assert from "node:assert/strict";
import test from "node:test";
import { MessageRole, MessageType } from "@prisma/client";
import { prisma } from "../src/db";
import { persistPeerCheckEvaluation } from "../src/services/rooms";

test("peer check review persists respondent and original check attribution", async () => {
  const saved: Array<Record<string, unknown>> = [];
  const originalCreate = prisma.message.create;
  const originalFindUser = prisma.user.findUnique;
  prisma.message.create = async (args) => {
    saved.push(args.data as unknown as Record<string, unknown>);
    return {
      id: `message-${saved.length}`,
      ...args.data,
      user: null,
    } as never;
  };
  prisma.user.findUnique = async (args) => ({
    id: args.where.id,
    name: args.where.id === "owner-1" ? "Original owner" : "Peer responder",
  }) as never;

  try {
    await persistPeerCheckEvaluation({
      roomId: "room-1",
      respondentId: "peer-1",
      reply: "It prevents races by serializing access.",
      result: {
        action: "peer_answer",
        check_owner_id: "owner-1",
        submitting_participant_id: "peer-1",
        question_turn_id: "turn-owner-1",
        understanding_status: "partial_or_misconception",
        understanding_feedback: "It is partly right; explain who holds the lock.",
        attempt_count: 1,
        attempts_remaining: 2,
        accurate_points: ["Prevents races."],
        missing_or_unclear: ["Lock ownership."],
      },
    });

    assert.equal(saved.length, 2);
    assert.equal(saved[0].userId, "peer-1");
    assert.equal(saved[0].role, MessageRole.USER);
    assert.equal(saved[0].messageType, MessageType.UNDERSTANDING_CHECK);
    assert.equal(saved[0].questionTurnId, "turn-owner-1");
    assert.equal((saved[0].metadata as Record<string, unknown>).checkOwnerId, "owner-1");
    assert.equal((saved[0].metadata as Record<string, unknown>).respondentId, "peer-1");

    assert.equal(saved[1].userId, "owner-1");
    assert.equal(saved[1].role, MessageRole.ASSISTANT);
    assert.equal(saved[1].messageType, MessageType.UNDERSTANDING_CHECK);
    assert.equal(saved[1].questionTurnId, "turn-owner-1");
    assert.equal((saved[1].metadata as Record<string, unknown>).stage, "peer_evaluation");
    assert.equal((saved[1].metadata as Record<string, unknown>).attemptCount, 1);
    assert.match(String(saved[1].content), /Peer answer review - Peer responder/);
  } finally {
    prisma.message.create = originalCreate;
    prisma.user.findUnique = originalFindUser;
  }
});
