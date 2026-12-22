import assert from "node:assert/strict";
import test from "node:test";
import type { Request, Response } from "express";

process.env.DATABASE_URL ??= "postgresql://user:password@localhost:5432/study";
process.env.JWT_SECRET ??= "auth-test-secret-that-is-long-enough";
process.env.REDIS_URL ??= "redis://localhost:6379";
process.env.AI_SERVICE_URL ??= "http://localhost:8000";
process.env.AI_SERVICE_API_KEY ??= "auth-test-api-key-long-enough";
process.env.CLIENT_ORIGIN ??= "http://localhost:5173";
test("admin email normalization and require_admin return 401, 403, and 200", async () => {
  const { require_admin } = await import("../src/middleware/auth");
  const { config, isAdminEmail, parseAdminEmails } = await import("../src/config");
  const { prisma } = await import("../src/db");
  assert.deepEqual([...parseAdminEmails(" CTO@Example.com, ")], ["cto@example.com"]);
  const previousAdmins = config.ADMIN_EMAILS;
  config.ADMIN_EMAILS = parseAdminEmails(" CTO@Example.com, ");
  assert.equal(isAdminEmail(" cto@example.com "), true);
  assert.equal(isAdminEmail("learner@example.com"), false);

  async function invoke(email?: string) {
    let status: number | undefined;
    let body: unknown;
    let nextCalled = false;
    const req = { user: email === undefined ? undefined : { id: "user-id", email } };
    const res = {
      status(code: number) { status = code; return this; },
      json(value: unknown) { body = value; return this; },
    };
    await require_admin(req as Request, res as Response, () => { nextCalled = true; });
    return { status, body, nextCalled };
  }

  assert.equal((await invoke()).status, 401);
  const delegate = prisma.user;
  const originalFindUnique = delegate.findUnique;
  try {
    delegate.findUnique = (async () => ({ email: "learner@example.com" })) as typeof delegate.findUnique;
    const denied = await invoke("stale-token@example.com");
    assert.equal(denied.status, 403);
    assert.equal(denied.nextCalled, false);

    delegate.findUnique = (async () => ({ email: "CTO@example.com" })) as typeof delegate.findUnique;
    const allowed = await invoke("stale-token@example.com");
    assert.equal(allowed.status, undefined);
    assert.equal(allowed.nextCalled, true);
  } finally {
    delegate.findUnique = originalFindUnique;
    config.ADMIN_EMAILS = previousAdmins;
  }
});

test("multi-stage usage summary and room rollups aggregate idempotent events accurately", async () => {
  const { prisma } = await import("../src/db");
  const { getRoomUsageRollups, getUsageSummary } = await import("../src/services/usage");
  const events = [
    { roomId: "room-a", stage: "router", provider: "groq", model: "qwen/qwen3.8-27b", pricingVersion: "v1", inputTokens: 100, outputTokens: 10, cachedTokens: 5, reasoningTokens: 0, estimatedCostUsd: 0.0001 },
    { roomId: "room-a", stage: "query_rewriter", provider: "groq", model: "openai/gpt-oss-20b", pricingVersion: "v1", inputTokens: 80, outputTokens: 8, cachedTokens: 0, reasoningTokens: 0, estimatedCostUsd: 0.00002 },
    { roomId: "room-a", stage: "quiz_gen", provider: "groq", model: "qwen/qwen3.8-27b", pricingVersion: "v1", inputTokens: 200, outputTokens: 70, cachedTokens: 0, reasoningTokens: 20, estimatedCostUsd: 0.00044 },
    { roomId: "room-a", stage: "repair", provider: "groq", model: "qwen/qwen3.8-27b", pricingVersion: "v1", inputTokens: 150, outputTokens: 30, cachedTokens: 0, reasoningTokens: 0, estimatedCostUsd: 0.00024 },
  ];
  const eventDelegate = prisma.llmUsageEvent;
  const roomDelegate = prisma.room;
  const originalAggregate = eventDelegate.aggregate;
  const originalGroupBy = eventDelegate.groupBy;
  const originalRoomFind = roomDelegate.findMany;
  const aggregate = (rows: typeof events) => ({
    _count: { _all: rows.length },
    _sum: {
      inputTokens: rows.reduce((total, row) => total + row.inputTokens, 0),
      outputTokens: rows.reduce((total, row) => total + row.outputTokens, 0),
      cachedTokens: rows.reduce((total, row) => total + row.cachedTokens, 0),
      reasoningTokens: rows.reduce((total, row) => total + row.reasoningTokens, 0),
      estimatedCostUsd: rows.reduce((total, row) => total + row.estimatedCostUsd, 0),
    },
  });
  try {
    eventDelegate.aggregate = (async (args: { where?: { roomId?: string; stage?: { in: string[] } } }) => {
      const selected = events.filter((row) => (!args.where?.roomId || row.roomId === args.where.roomId)
        && (!args.where?.stage?.in || args.where.stage.in.includes(row.stage)));
      return aggregate(selected) as never;
    }) as typeof eventDelegate.aggregate;
    eventDelegate.groupBy = (async (args: { by: string[]; where?: { roomId?: string } }) => {
      const selected = events.filter((row) => !args.where?.roomId || row.roomId === args.where.roomId);
      const keys = args.by;
      const groups = new Map<string, typeof events>();
      for (const row of selected) {
        const key = keys.map((field) => String(row[field as keyof typeof row] ?? "")).join("|");
        groups.set(key, [...(groups.get(key) ?? []), row]);
      }
      return [...groups.entries()].map(([key, rows]) => {
        const values = key.split("|");
        return { ...Object.fromEntries(keys.map((field, index) => [field, values[index]])), ...aggregate(rows) };
      }) as never;
    }) as typeof eventDelegate.groupBy;
    roomDelegate.findMany = (async () => [{ id: "room-a", name: "Algorithms" }]) as typeof roomDelegate.findMany;

    const summary = await getUsageSummary();
    assert.equal(summary.totals.calls, 4);
    assert.equal(summary.totals.inputTokens, 530);
    assert.equal(summary.totals.outputTokens, 118);
    assert.equal(summary.routing.calls, 2);
    assert.equal(summary.generation.calls, 2);
    assert.equal(summary.stageBreakdown.length, 4);

    const rooms = await getRoomUsageRollups();
    assert.equal(rooms.length, 1);
    assert.equal(rooms[0].roomName, "Algorithms");
    assert.equal(rooms[0].estimatedUsd, 0.0008);
  } finally {
    eventDelegate.aggregate = originalAggregate;
    eventDelegate.groupBy = originalGroupBy;
    roomDelegate.findMany = originalRoomFind;
  }
});
