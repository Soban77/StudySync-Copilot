import assert from "node:assert/strict";
import test from "node:test";
import { prisma } from "../src/db";
import { createQuizAttempt, selectFollowupQuizQuestions } from "../src/services/quizzes";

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
