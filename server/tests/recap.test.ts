import assert from "node:assert/strict";
import test from "node:test";
import { buildRecapData, getParticipantOpenChecks, summarizeCatchUp } from "../src/services/recap";

test("recap deduplicates topics and anchors while counting completed quiz and explanation data", () => {
  const recap = buildRecapData({
    messages: [
      {
        id: "answer-1", messageType: "RAG", questionTurnId: "turn-1", content: "B-tree deletion restores balance. Rotations move keys between nodes.",
        createdAt: new Date("2026-01-01T00:00:00Z"), metadata: { anchors: [{ document_id: "doc-1", filename: "trees.pdf", page: 14, section: "Deletion" }] },
      },
      {
        id: "supplement-1", messageType: "SUPPLEMENTARY_EXPLANATION", questionTurnId: "turn-1", content: "B-tree deletion restores balance. Rotations move keys between nodes.",
        createdAt: new Date("2026-01-01T00:01:00Z"), metadata: { sources: [{ document_id: "doc-1", filename: "trees.pdf", page: 14, section: "Deletion" }] },
      },
      {
        id: "check-prompt", messageType: "UNDERSTANDING_CHECK", questionTurnId: "turn-1", content: "Understanding check\nHow does deletion preserve balance?",
        createdAt: new Date("2026-01-01T00:02:00Z"), metadata: { stage: "initial_question" },
      },
      {
        id: "check-miss", messageType: "UNDERSTANDING_CHECK", questionTurnId: "turn-1", content: "Needs another attempt",
        createdAt: new Date("2026-01-01T00:03:00Z"), metadata: { stage: "evaluation", status: "partial_or_misconception", attemptCount: 2 },
      },
    ],
    documents: [{ id: "doc-1", filename: "trees.pdf" }, { id: "doc-2", filename: "graphs.pdf" }],
    quizAttempts: [{
      attemptId: "quiz-attempt-1",
      questionTurnId: "turn-1",
      questions: [
        { question: "When does a B-tree node split?", correct_option: "A" },
        { question: "What moves during rotation?", correct_option: "B" },
      ],
      answers: [{ questionIndex: 0, selectedOption: "C" }, { questionIndex: 1, selectedOption: "B" }],
    }],
    openChecks: [{ question_turn_id: "turn-open", topic: "Graphs", prompt: "Explain breadth first search", attempt_count: 1, attempts: 3 }],
  });

  assert.equal(recap.coveredTopics.length, 1);
  assert.equal(recap.coveredTopics[0].explanationCount, 1);
  assert.equal(recap.sources.length, 1);
  assert.equal(recap.sources[0].explanationCount, 1);
  assert.deepEqual(recap.sources[0].questionTurnIds, ["turn-1"]);
  assert.equal(recap.activity.completedExplanations, 1);
  assert.equal(recap.activity.completedQuizAttempts, 1);
  assert.ok(recap.groupWeakSpots.some((spot) => spot.label === "When does a B-tree node split?" && spot.averageQuizScore === 0));
  assert.ok(recap.groupWeakSpots.some((spot) => spot.label === "How does deletion preserve balance?" && spot.missedChecks === 1));
  assert.equal(recap.suggestedNext.length, 2);
  assert.equal(recap.suggestedNext[1].reason, "your_open_check");
});

test("empty recap is safe and produces no weak spots or topics", () => {
  const recap = buildRecapData({ messages: [], documents: [], quizAttempts: [], openChecks: [] });
  assert.deepEqual(recap.coveredTopics, []);
  assert.deepEqual(recap.sources, []);
  assert.deepEqual(recap.groupWeakSpots, []);
  assert.deepEqual(recap.suggestedNext, []);
  assert.deepEqual(recap.activity, { completedExplanations: 0, completedQuizAttempts: 0, activeDocuments: 0 });
});

test("open-check lookup requests only the authenticated participant and degrades to empty", async () => {
  let requestedUrl = "";
  let serviceKey = "";
  const checks = await getParticipantOpenChecks("room-a", "student-a", async (input, init) => {
    requestedUrl = String(input);
    serviceKey = new Headers(init?.headers).get("x-service-key") ?? "";
    return new Response(JSON.stringify({ checks: [{ question_turn_id: "turn-a", prompt: "Check" }] }), { status: 200 });
  });
  assert.match(requestedUrl, /pending-checks\/room-a\/student-a$/);
  assert.ok(serviceKey.length > 0);
  assert.deepEqual(checks, [{ question_turn_id: "turn-a", prompt: "Check" }]);

  const unavailable = await getParticipantOpenChecks("room-a", "student-a", async () => new Response("", { status: 503 }));
  assert.deepEqual(unavailable, []);
});

test("catch-me-up falls back deterministically for rate limits and unavailable AI", async () => {
  const recap = buildRecapData({
    messages: [],
    documents: [{ id: "doc-a", filename: "lecture.pdf" }],
    quizAttempts: [],
    openChecks: [],
  });
  const limited = await summarizeCatchUp(recap, async () => { throw new Error("rate_limited"); });
  assert.equal(limited.mode, "deterministic");
  assert.equal(limited.fallbackReason, "rate_limited");
  assert.match(limited.summary, /No completed explanations/);

  const unavailable = await summarizeCatchUp(recap, async () => { throw new Error("unavailable"); });
  assert.equal(unavailable.mode, "deterministic");
  assert.equal(unavailable.fallbackReason, "unavailable");
});
