import assert from "node:assert/strict";
import test from "node:test";
import { gradeQuizAttempt, type QuizQuestion } from "../src/services/quiz-grading";

const questions: QuizQuestion[] = [
  {
    question: "Which value is correct?",
    options: ["one", "two", "three", "four"],
    correct_option: "A",
    explanation: "The document identifies one as the correct value.",
  },
  {
    question: "Which choice is correct?",
    options: ["red", "blue", "green", "gold"],
    correct_option: "C",
    explanation: "Green matches the described case.",
  },
  {
    question: "Select the correct option.",
    options: ["north", "south", "east", "west"],
    correct_option: "D",
    explanation: "The answer is west.",
  },
];

test("full completion grades correct answers against all questions", () => {
  const result = gradeQuizAttempt(
    questions,
    [
      { questionIndex: 0, selectedOption: "A" },
      { questionIndex: 1, selectedOption: "B" },
      { questionIndex: 2, selectedOption: "D" },
    ],
    "COMPLETED",
    true,
  );
  assert.equal(result.attemptedCount, 3);
  assert.equal(result.correctCount, 2);
  assert.equal(result.scorePct, 66.67);
  assert.equal(result.review[1].correctOption, "C");
  assert.equal(result.review[1].explanation, "Green matches the described case.");
});

test("early exit scores only attempted questions and preserves wrong-answer review", () => {
  const result = gradeQuizAttempt(
    questions,
    [
      { questionIndex: 0, selectedOption: "A" },
      { questionIndex: 1, selectedOption: "B" },
      { questionIndex: 2, selectedOption: null },
    ],
    "EXITED_EARLY",
    true,
  );
  assert.equal(result.attemptedCount, 2);
  assert.equal(result.correctCount, 1);
  assert.equal(result.scorePct, 50);
  assert.equal(result.review.length, questions.length);
  assert.equal(result.review[2].selectedOption, null);
  assert.equal(result.review[2].correctOption, "D");
  assert.equal(result.review[1].correct, false);
  assert.equal(result.review[1].explanation, "Green matches the described case.");
});

test("exit without scoring still reviews every question and unanswered item", () => {
  const result = gradeQuizAttempt(
    questions,
    [{ questionIndex: 0, selectedOption: "A" }],
    "EXITED_EARLY",
    false,
  );
  assert.equal(result.attemptedCount, 1);
  assert.equal(result.correctCount, 0);
  assert.equal(result.scorePct, null);
  assert.equal(result.review.length, questions.length);
  assert.equal(result.review[0].selectedOption, "A");
  assert.equal(result.review[1].selectedOption, null);
  assert.equal(result.review[2].explanation, "The answer is west.");
});
