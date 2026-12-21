import assert from "node:assert/strict";
import test from "node:test";
import { prisma } from "../src/db";
import { createQuizAttempt, documentIndexReadiness, generateGeneralQuiz, selectFollowupQuizQuestions } from "../src/services/quizzes";
import { HttpError } from "../src/middleware/errors";
import { generateSchema } from "../src/routes/quizzes";

test("document quiz generation route accepts each difficulty and rejects invalid values or missing IDs", () => {
  for (const difficulty of ["easy", "medium", "hard"] as const) {
    assert.deepEqual(generateSchema.parse({ roomId: "room-a", documentId: "doc-a", difficulty }), {
      roomId: "room-a", documentId: "doc-a", difficulty,
    });
  }
  for (const difficulty of ["Easy", "expert", ""] as const) {
    assert.equal(generateSchema.safeParse({ roomId: "room-a", documentId: "doc-a", difficulty }).success, false);
  }
  assert.equal(generateSchema.safeParse({ roomId: "room-a", difficulty: "easy" }).success, false);
});

test("unindexed quiz generation returns 409 with current document readiness", async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => String(input).includes("/quiz/generate")
    ? new Response("No indexed passages", { status: 404 })
    : new Response(JSON.stringify({ document_id: "doc-a", status: "indexing", chunk_count: 0 }), { status: 200 });
  try {
    await assert.rejects(
      generateGeneralQuiz("room-a", "doc-a", "easy"),
      (error: unknown) => error instanceof HttpError
        && error.status === 409
        && error.details?.documentStatus === "indexing"
        && error.details?.chunkCount === 0,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
  assert.deepEqual(documentIndexReadiness("doc-a", 6), {
    documentId: "doc-a", status: "ready", chunkCount: 6,
  });
});

function followupQuiz(count: number) {
  return {
    mode: "followup",
    difficulty: "followup",
    questions: Array.from({ length: count }, (_, index) => ({
      question: `Question ${index + 1}?`,
      options: ["first", "second", "third", "fourth"],
      correct_option: "A",
      explanation: "The first option is correct.",
    })),
  };
}

test("server persists follow-up quizzes with one to three questions", async () => {
  const persistedCounts: number[] = [];
  const delegate = prisma.quizAttempt;
  const originalCreate = delegate.create;
  delegate.create = async (args) => {
    persistedCounts.push(args.data.totalQuestions);
    return args.data as never;
  };

  try {
    for (const count of [1, 2, 3]) {
      const { attempt, offer } = await createQuizAttempt(
        "room-a",
        "student-a",
        followupQuiz(count),
        "followup",
      );
      assert.equal(attempt.totalQuestions, count);
      assert.equal(offer.totalQuestions, count);
    }

    assert.deepEqual(persistedCounts, [1, 2, 3]);
    await assert.rejects(createQuizAttempt("room-a", "student-a", followupQuiz(0), "followup"));
    await assert.rejects(createQuizAttempt("room-a", "student-a", followupQuiz(4), "followup"));
    assert.deepEqual(persistedCounts, [1, 2, 3]);
  } finally {
    delegate.create = originalCreate;
  }
});

test("follow-up quiz length selection returns exactly one, two, or three questions", () => {
  const quiz = followupQuiz(3);
  for (const count of [1, 2, 3]) {
    assert.equal(selectFollowupQuizQuestions(quiz.questions, count).length, count);
  }
  assert.throws(() => selectFollowupQuizQuestions(quiz.questions, 0));
  assert.throws(() => selectFollowupQuizQuestions(quiz.questions, 4));
});

test("requested document quiz source anchors survive server validation and persistence", async () => {
  const delegate = prisma.quizAttempt;
  const originalCreate = delegate.create;
  let persistedQuestions: unknown;
  delegate.create = async (args) => {
    persistedQuestions = args.data.questions;
    return args.data as never;
  };
  const source = {
    source_doc_id: "doc-openmp",
    page_anchor: { document_id: "doc-openmp", filename: "OpenMP.pdf", page: 14 },
  };
  const quiz = {
    mode: "general",
    difficulty: "medium",
    questions: Array.from({ length: 10 }, (_, index) => ({
      question: `Question ${index + 1}?`,
      options: ["first", "second", "third", "fourth"],
      correct_option: "A",
      explanation: "The source supports this answer.",
      ...source,
    })),
  };
  try {
    const { offer } = await createQuizAttempt("room-a", "student-a", quiz, "requested");
    assert.equal(offer.reason, "requested");
    assert.deepEqual((persistedQuestions as Array<{ source_doc_id: string; page_anchor: typeof source.page_anchor }>)[0], {
      question: "Question 1?",
      options: ["first", "second", "third", "fourth"],
      correct_option: "A",
      explanation: "The source supports this answer.",
      ...source,
    });
  } finally {
    delegate.create = originalCreate;
  }
});
