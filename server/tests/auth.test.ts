import assert from "node:assert/strict";
import test from "node:test";
import jwt from "jsonwebtoken";
import type { Request, Response } from "express";

process.env.DATABASE_URL ??= "postgresql://user:password@localhost:5432/study";
process.env.JWT_SECRET ??= "auth-test-secret-that-is-long-enough";
process.env.REDIS_URL ??= "redis://localhost:6379";
process.env.AI_SERVICE_URL ??= "http://localhost:8000";
process.env.AI_SERVICE_API_KEY ??= "auth-test-api-key-long-enough";
process.env.CLIENT_ORIGIN ??= "http://localhost:5173";

test("requireAuth returns clear 401 responses for missing, expired, and invalid tokens", async () => {
  const { requireAuth } = await import("../src/middleware/auth");
  const expiredToken = jwt.sign(
    { email: "student@example.com" },
    process.env.JWT_SECRET!,
    { subject: "student-id", expiresIn: -1 },
  );
  const validToken = jwt.sign(
    { email: "student@example.com" },
    process.env.JWT_SECRET!,
    { subject: "student-id", expiresIn: "1h" },
  );

  function invoke(authorization?: string) {
    let status: number | undefined;
    let body: unknown;
    let nextCalled = false;
    const req = {
      header: () => authorization,
    };
    const res = {
      status(code: number) {
        status = code;
        return this;
      },
      json(value: unknown) {
        body = value;
        return this;
      },
    };

    requireAuth(req as Request, res as Response, () => { nextCalled = true; });
    return { status, body, nextCalled, req };
  }

  const missing = invoke();
  assert.equal(missing.status, 401);
  assert.deepEqual(missing.body, { error: "Authentication required." });
  assert.equal(missing.nextCalled, false);

  const expired = invoke(`Bearer ${expiredToken}`);
  assert.equal(expired.status, 401);
  assert.deepEqual(expired.body, { error: "Session expired. Please sign in again." });
  assert.equal(expired.nextCalled, false);

  const invalid = invoke(`Bearer ${validToken}tampered`);
  assert.equal(invalid.status, 401);
  assert.deepEqual(invalid.body, { error: "Invalid session. Please sign in again." });
  assert.equal(invalid.nextCalled, false);

  const authorized = invoke(`bearer ${validToken}`);
  assert.equal(authorized.status, undefined);
  assert.equal(authorized.nextCalled, true);
  assert.deepEqual(authorized.req.user, {
    id: "student-id",
    email: "student@example.com",
  });
});
