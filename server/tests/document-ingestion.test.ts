import assert from "node:assert/strict";
import test from "node:test";
import { persistIngestedDocument } from "../src/services/document-ingestion";
import { prisma } from "../src/db";
import { cleanupIncompleteAiUserTurn } from "../src/services/ai-turns";
import { setRoomEmitter } from "../src/services/room-events";
import { duplicateUploadConflict, uploadReadinessMetadata } from "../src/routes/documents";

test("near-duplicate uploads return 409 without override and allow warning passthrough", () => {
  const conflict = duplicateUploadConflict({ duplicateStatus: "blocked", allowDuplicate: false, similarFilename: "lecture-old.pdf", overlapRatio: 0.94 });
  assert.equal(conflict?.status, 409);
  assert.equal(conflict?.body.similarFilename, "lecture-old.pdf");
  assert.equal(conflict?.body.overlapRatio, 0.94);
  assert.equal(duplicateUploadConflict({ duplicateStatus: "blocked", allowDuplicate: true }), null);
  assert.equal(duplicateUploadConflict({ duplicateStatus: "warning", allowDuplicate: false }), null);
});

test("upload readiness uses the same status and chunkCount fields consumed by the client", () => {
  const uploaded = uploadReadinessMetadata({ id: "doc-a", filename: "lecture.pdf" }, 11);
  assert.deepEqual(uploaded, {
    id: "doc-a", filename: "lecture.pdf", status: "ready", chunkCount: 11,
  });
  assert.equal("indexStatus" in uploaded, false);
});

test("removes ingested vectors if document metadata persistence fails", async () => {
  const calls: string[] = [];
  const persistenceError = new Error("database unavailable");

  await assert.rejects(
    persistIngestedDocument({
      roomId: "room-a",
      documentId: "document-a",
      persist: async () => {
        calls.push("persist");
        throw persistenceError;
      },
      deleteVectors: async (roomId, documentId) => {
        calls.push(`delete:${roomId}:${documentId}`);
      },
    }),
    (error) => error === persistenceError,
  );
  assert.deepEqual(calls, ["persist", "delete:room-a:document-a"]);
});

test("an interrupted ask stream removes its user turn and broadcasts the removal", async () => {
  const deleted: unknown[] = [];
  const events: unknown[][] = [];
  const originalDelete = prisma.message.delete;
  setRoomEmitter((roomId, event, payload) => events.push([roomId, event, payload]));
  prisma.message.delete = async (args) => {
    deleted.push(args.where);
    return {} as never;
  };
  try {
    assert.equal(await cleanupIncompleteAiUserTurn("room-a", "user-turn-a", false), true);
    assert.deepEqual(deleted, [{ id: "user-turn-a" }]);
    assert.deepEqual(events, [["room-a", "message-removed", { roomId: "room-a", messageId: "user-turn-a" }]]);
  } finally {
    prisma.message.delete = originalDelete;
    setRoomEmitter(() => undefined);
  }
});

test("incomplete-turn cleanup leaves a user turn intact if the assistant response was persisted", async () => {
  const originalDelete = prisma.message.delete;
  prisma.message.delete = async () => { throw new Error("must not delete a completed turn"); };
  try {
    assert.equal(await cleanupIncompleteAiUserTurn("room-a", "user-turn-a", true), false);
  } finally {
    prisma.message.delete = originalDelete;
  }
});

test("vector cleanup failure is logged without replacing the persistence error", async () => {
  const persistenceError = new Error("database unavailable");
  const cleanupError = new Error("AI service unavailable");
  const originalConsoleError = console.error;
  const logged: unknown[][] = [];
  console.error = (...args: unknown[]) => logged.push(args);

  try {
    await assert.rejects(
      persistIngestedDocument({
        roomId: "room-a",
        documentId: "document-a",
        persist: async () => { throw persistenceError; },
        deleteVectors: async () => { throw cleanupError; },
      }),
      (error) => error === persistenceError,
    );
    assert.equal(logged.length, 1);
    assert.equal(logged[0][1], cleanupError);
  } finally {
    console.error = originalConsoleError;
  }
});
