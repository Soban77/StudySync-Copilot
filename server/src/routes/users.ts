import { Router } from "express";
import { z } from "zod";
import { prisma } from "../db";
import { requireAuth } from "../middleware/auth";

export const usersRouter = Router();
usersRouter.use(requireAuth);

usersRouter.get("/search", async (req, res, next) => {
  try {
    const { email } = z.object({
      email: z.string().trim().email().max(254),
    }).parse(req.query);
    const user = await prisma.user.findFirst({
      where: { email: { equals: email.toLowerCase(), mode: "insensitive" } },
      select: { id: true, name: true, email: true },
    });
    res.json({ user });
  } catch (error) {
    next(error);
  }
});
