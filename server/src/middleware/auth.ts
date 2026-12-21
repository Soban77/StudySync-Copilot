import type { NextFunction, Request, Response } from "express";
import jwt from "jsonwebtoken";
import { z } from "zod";
import { config, isAdminEmail } from "../config";
import { prisma } from "../db";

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

export async function require_admin(req: Request, res: Response, next: NextFunction): Promise<void> {
  if (!req.user?.id) {
    res.status(401).json({ error: "Authentication required." });
    return;
  }
  try {
    const identity = await prisma.user.findUnique({
      where: { id: req.user.id },
      select: { email: true },
    });
    if (!identity?.email) {
      res.status(401).json({ error: "Authenticated identity could not be verified." });
      return;
    }
    req.user.email = identity.email;
    if (!isAdminEmail(identity.email)) {
      res.status(403).json({ error: "Administrator access required." });
      return;
    }
    next();
  } catch (error) {
    next(error);
  }
}
