import { Router } from "express";
import { z } from "zod";
import { requireAuth } from "../middleware/auth";
import { HttpError } from "../middleware/errors";
import { requireMembership } from "../services/rooms";
import { randomUUID } from "node:crypto";
import {
  acceptQuizAttempt,
  canRequestDocumentQuiz,
  createQuizAttempt,
  declineQuizAttempt,
  generateGeneralQuiz,
  getPendingQuizAttempt,
  getOwnedAttempt,
  submitQuizAttempt,
  toClientAttempt,
} from "../services/quizzes";

export const quizzesRouter = Router();
quizzesRouter.use(requireAuth);

const attemptKeySchema = z.object({
  roomId: z.string().min(1).max(128),
  quizId: z.string().uuid(),
});
const acceptSchema = attemptKeySchema.extend({ questionCount: z.number().int().min(1).max(3).optional() });
export const generateSchema = z.object({
  roomId: z.string().min(1).max(128),
  documentId: z.string().min(1).max(128),
  difficulty: z.enum(["easy", "medium", "hard"]),
});
const submitSchema = z.object({
  roomId: z.string().min(1).max(128),
  quizId: z.string().uuid(),
  status: z.enum(["COMPLETED", "EXITED_EARLY"]),
  scoreAttempted: z.boolean(),
  answers: z.array(z.object({
    questionIndex: z.number().int().min(0).max(9),
    selectedOption: z.enum(["A", "B", "C", "D"]).nullable(),
  }).strict()).max(10),
}).strict();

quizzesRouter.post("/generate", async (req, res, next) => {
  try {
    const parsed = generateSchema.safeParse(req.body);
    if (!parsed.success) throw new HttpError(400, "A room, document, and difficulty are required");
    const { roomId, documentId, difficulty } = parsed.data;
    await requireMembership(req.user!.id, roomId);
    if (!await canRequestDocumentQuiz(roomId, documentId)) {
      throw new HttpError(404, "Study document not found in this room");
    }
    const quiz = await generateGeneralQuiz(roomId, documentId, difficulty, req.user!.id, randomUUID());
    const { offer, attempt } = await createQuizAttempt(
      roomId,
      req.user!.id,
      quiz,
      "requested",
    );
    res.status(201).json({ offer, attempt: toClientAttempt(attempt) });
  } catch (error) {
    next(error);
  }
});

quizzesRouter.get("/pending", async (req, res, next) => {
  try {
    const parsed = z.object({ roomId: z.string().min(1).max(128) }).safeParse(req.query);
    if (!parsed.success) throw new HttpError(400, "A roomId query parameter is required");
    const { roomId } = parsed.data;
    await requireMembership(req.user!.id, roomId);
    res.json(await getPendingQuizAttempt(roomId, req.user!.id));
  } catch (error) {
    next(error);
  }
});

quizzesRouter.get("/:attemptId", async (req, res, next) => {
  try {
    const parsed = attemptKeySchema.safeParse(req.query);
    if (!parsed.success) throw new HttpError(400, "A roomId and quizId are required");
    const { roomId, quizId } = parsed.data;
    await requireMembership(req.user!.id, roomId);
    res.json(toClientAttempt(await getOwnedAttempt(
      req.params.attemptId,
      quizId,
      roomId,
      req.user!.id,
    )));
  } catch (error) {
    next(error);
  }
});

quizzesRouter.post("/:attemptId/accept", async (req, res, next) => {
  try {
    const parsed = acceptSchema.safeParse(req.body);
    if (!parsed.success) throw new HttpError(400, "A roomId and quizId are required");
    const { roomId, quizId } = parsed.data;
    await requireMembership(req.user!.id, roomId);
    const attempt = await acceptQuizAttempt(
      req.params.attemptId,
      quizId,
      roomId,
      req.user!.id,
      parsed.data.questionCount,
    );
    res.json(toClientAttempt(attempt));
  } catch (error) {
    next(error);
  }
});

quizzesRouter.post("/:attemptId/decline", async (req, res, next) => {
  try {
    const parsed = attemptKeySchema.safeParse(req.body);
    if (!parsed.success) throw new HttpError(400, "A roomId and quizId are required");
    const { roomId, quizId } = parsed.data;
    await requireMembership(req.user!.id, roomId);
    await declineQuizAttempt(req.params.attemptId, quizId, roomId, req.user!.id);
    res.status(204).end();
  } catch (error) {
    next(error);
  }
});

quizzesRouter.post("/:attemptId/submit", async (req, res, next) => {
  try {
    const parsed = submitSchema.safeParse(req.body);
    if (!parsed.success) throw new HttpError(400, "Quiz submission is invalid");
    const { roomId, quizId, status, scoreAttempted, answers } = parsed.data;
    if (status === "COMPLETED" && !scoreAttempted) {
      throw new HttpError(400, "A completed quiz must be scored");
    }
    await requireMembership(req.user!.id, roomId);
    res.json(await submitQuizAttempt(
      req.params.attemptId,
      quizId,
      roomId,
      req.user!.id,
      answers,
      status,
      scoreAttempted,
    ));
  } catch (error) {
    next(error);
  }
});
