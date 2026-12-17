import assert from "node:assert/strict";
import test from "node:test";
import { QuizAttemptStatus } from "@prisma/client";
import {
  documentCoverageRatio,
  nextQuizOfferStatus,
  shouldOfferCoverageQuiz,
} from "../src/services/quiz-workflow";

test("quiz offer stays opt-in until accepted or declined", () => {
  assert.equal(
    nextQuizOfferStatus(QuizAttemptStatus.OFFERED, "accept"),
    QuizAttemptStatus.IN_PROGRESS,
  );
  assert.equal(
    nextQuizOfferStatus(QuizAttemptStatus.OFFERED, "decline"),
    QuizAttemptStatus.DECLINED,
  );
  assert.equal(nextQuizOfferStatus(QuizAttemptStatus.IN_PROGRESS, "decline"), null);
});

test("document coverage offers a quiz at 75 percent, not below it", () => {
  assert.equal(documentCoverageRatio(2, 4) >= 0.75, false);
  assert.equal(documentCoverageRatio(3, 4) >= 0.75, true);
  assert.equal(documentCoverageRatio(9, 8), 1);
  assert.equal(shouldOfferCoverageQuiz(documentCoverageRatio(2, 4), false), false);
  assert.equal(shouldOfferCoverageQuiz(documentCoverageRatio(3, 4), false), true);
  assert.equal(shouldOfferCoverageQuiz(documentCoverageRatio(4, 4), true), false);
});
