import assert from "node:assert/strict";
import test from "node:test";
import { canChooseDocumentQuizDifficulty, quizReadinessFromConflict } from "../src/quiz-readiness";

test("unindexed 409 keeps difficulty choices locked until polling reports passages ready", () => {
  const difficultyOptions = ["easy", "medium", "hard"] as const;
  const afterConflict = quizReadinessFromConflict(409);
  assert.equal(afterConflict, "indexing");
  assert.deepEqual(
    difficultyOptions.filter(() => canChooseDocumentQuizDifficulty(afterConflict ?? undefined, 0)),
    [],
  );

  const polledReadyStatus = "ready" as const;
  const polledChunkCount = 12;
  assert.deepEqual(
    difficultyOptions.filter(() => canChooseDocumentQuizDifficulty(polledReadyStatus, polledChunkCount)),
    ["easy", "medium", "hard"],
  );
});

test("failed or empty indexes never enable difficulty selection", () => {
  assert.equal(canChooseDocumentQuizDifficulty("failed", 9), false);
  assert.equal(canChooseDocumentQuizDifficulty("ready", 0), false);
});
