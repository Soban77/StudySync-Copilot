import type { NextFunction, Request, Response } from "express";
import jwt from "jsonwebtoken";
import { z } from "zod";
import { config } from "../config";

const tokenSchema = z.object({ sub: z.string().min(1), email: z.string().email() });

export function requireAuth(req: Request, res: Response, next: NextFunction): void {
  const authorization = req.header("authorization");
  const token = authorization?.match(/^Bearer\s+(.+)$/i)?.[1].trim();
  if (!token) {
    res.status(401).json({ error: "Authentication required." });
    return;
  }

  try {
    const claims = tokenSchema.parse(jwt.verify(token, config.JWT_SECRET));
    req.user = { id: claims.sub, email: claims.email };
    next();
  } catch (error) {
    res.status(401).json({
      error: error instanceof jwt.TokenExpiredError
        ? "Session expired. Please sign in again."
        : "Invalid session. Please sign in again.",
    });
  }
}
