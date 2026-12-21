import { Router } from "express";
import { isAdminEmail } from "../config";
import { prisma } from "../db";
import { requireAuth, require_admin } from "../middleware/auth";
import { getRoomUsageRollups, getUsageSummary } from "../services/usage";

export const adminUsageRouter = Router();

adminUsageRouter.get("/usage/access", requireAuth, async (req, res, next) => {
  try {
    const identity = await prisma.user.findUnique({ where: { id: req.user!.id }, select: { email: true } });
    res.json({ isAdmin: isAdminEmail(identity?.email) });
  } catch (error) {
    next(error);
  }
});

adminUsageRouter.get("/usage/summary", requireAuth, require_admin, async (_req, res, next) => {
  try {
    res.json(await getUsageSummary());
  } catch (error) {
    next(error);
  }
});

adminUsageRouter.get("/usage/rooms", requireAuth, require_admin, async (_req, res, next) => {
  try {
    res.json(await getRoomUsageRollups());
  } catch (error) {
    next(error);
  }
});
