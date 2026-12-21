import { randomUUID } from "node:crypto";
import {
  MessageRole,
  MessageType,
  Prisma,
  QuizAttemptStatus,
  QuizMode,
} from "@prisma/client";
import { z } from "zod";
import { config } from "../config";
import { HttpError } from "../middleware/errors";
import { prisma } from "../db";
import { emitRoomEvent, emitUserEvent } from "./room-events";
import {
  gradeQuizAttempt,
  type QuizAnswer,
  type QuizQuestion,
} from "./quiz-grading";
import {
  documentCoverageRatio,
  nextQuizOfferStatus,
  shouldOfferCoverageQuiz,
} from "./quiz-workflow";

const optionSchema = z.enum(["A", "B", "C", "D"]);
const quizPageAnchorSchema = z.object({
  document_id: z.string().min(1),
  filename: z.string().min(1),
  page: z.number().int().positive(),
}).strict();
const questionSchema = z.object({
  question: z.string().min(1),
  options: z.array(z.string().min(1)).length(4),
  correct_option: optionSchema,
  explanation: z.string().min(1),
  beyond_pdf: z.boolean().optional(),
  source_doc_id: z.string().min(1).optional(),
  page_anchor: quizPageAnchorSchema.optional(),
}).strict().superRefine((question, context) => {
  if (new Set(question.options.map((option) => option.trim().toLowerCase())).size !== 4) {
    context.addIssue({ code: "custom", message: "Question options must be distinct" });
  }
  if (question.page_anchor && question.source_doc_id !== question.page_anchor.document_id) {
    context.addIssue({ code: "custom", message: "Quiz source document must match its page anchor" });
  }
});
const generatedQuizSchema = z.discriminatedUnion("mode", [
  z.object({
    mode: z.literal("followup"),
    difficulty: z.literal("followup"),
    questions: z.array(questionSchema).min(1).max(3),
  }).strict(),
  z.object({
    mode: z.literal("general"),
    difficulty: z.enum(["easy", "medium", "hard"]),
    questions: z.array(questionSchema).length(10),
  }).strict(),
]);
const sourceSchema = z.object({
  page: z.number().int().positive(),
  document_id: z.string().min(1),
  total_pages: z.number().int().positive(),
});

export type QuizOffer = {
  attemptId: string;
  quizId: string;
  roomId: string;
  userId: string;
  mode: "followup" | "general";
  difficulty: "followup" | "easy" | "medium" | "hard";
  totalQuestions: number;
  reason: "followup" | "coverage" | "requested";
};

export type DocumentIndexReadiness = {
  documentId: string;
  status: "indexing" | "ready" | "failed";
  chunkCount: number;
};

export function documentIndexReadiness(documentId: string, chunkCount: number): DocumentIndexReadiness {
  const safeChunkCount = Number.isFinite(chunkCount) ? Math.max(0, Math.trunc(chunkCount)) : 0;
  return {
    documentId,
    status: safeChunkCount > 0 ? "ready" : "indexing",
    chunkCount: safeChunkCount,
  };
}

export async function getDocumentIndexReadiness(
  roomId: string,
  documentId: string,
): Promise<DocumentIndexReadiness> {
  const url = new URL(`${config.AI_SERVICE_URL}/document-status`);
  url.searchParams.set("room_id", roomId);
  url.searchParams.set("document_id", documentId);
  let response: Response;
  try {
    response = await fetch(url, {
      headers: { "x-service-key": config.AI_SERVICE_API_KEY },
    });
  } catch {
    throw new HttpError(503, "Document indexing status is temporarily unavailable");
  }
  if (!response.ok) {
    throw new HttpError(response.status >= 500 ? response.status : 502, "Document indexing status is unavailable");
  }
  const result = await response.json() as { chunk_count?: number; status?: string };
  if (result.status === "failed") {
    return { documentId, status: "failed", chunkCount: 0 };
  }
  return documentIndexReadiness(documentId, Number(result.chunk_count ?? 0));
}

export async function publishQuizOffer(
  roomId: string,
  participantId: string,
  rawQuiz: unknown,
  reason: QuizOffer["reason"],
  questionTurnId?: string,
) {
  const { offer } = await createQuizAttempt(roomId, participantId, rawQuiz, reason, questionTurnId);
  emitUserEvent(participantId, "quiz-offer", offer);
  return offer;
}

function hiddenQuestion(question: QuizQuestion) {
  const { correct_option: _correct, explanation: _explanation, ...visible } = question;
  return visible;
}

export async function createQuizAttempt(
  roomId: string,
  participantId: string,
  rawQuiz: unknown,
  reason: QuizOffer["reason"],
  questionTurnId?: string,
) {
  const quiz = generatedQuizSchema.parse(rawQuiz);
  const attemptId = randomUUID();
  const quizId = randomUUID();
  const attempt = await prisma.quizAttempt.create({
    data: {
      attemptId,
      quizId,
      roomId,
      questionTurnId: questionTurnId ?? null,
      participantId,
      mode: quiz.mode === "followup" ? QuizMode.FOLLOWUP : QuizMode.GENERAL,
      difficulty: quiz.difficulty,
      totalQuestions: quiz.questions.length,
      questions: quiz.questions,
    },
  });
  const offer: QuizOffer = {
    attemptId,
    quizId,
    roomId,
    userId: participantId,
    mode: quiz.mode,
    difficulty: quiz.difficulty,
    totalQuestions: quiz.questions.length,
    reason,
  };
  return { attempt, offer };
}

export async function closePendingQuizOffers(
  roomId: string,
  participantId: string,
  currentQuestionTurnId: string,
) {
  const closed = await prisma.quizAttempt.updateMany({
    where: {
      roomId,
      participantId,
      status: { in: [QuizAttemptStatus.OFFERED, QuizAttemptStatus.IN_PROGRESS] },
      OR: [
        { questionTurnId: null },
        { questionTurnId: { not: currentQuestionTurnId } },
      ],
    },
    data: { status: QuizAttemptStatus.DECLINED },
  });
  if (closed.count) {
    emitUserEvent(participantId, "quiz-offer-closed", {
      roomId,
      questionTurnId: currentQuestionTurnId,
    });
  }
}

export async function generateGeneralQuiz(
  roomId: string,
  documentId: string,
  difficulty: "easy" | "medium" | "hard",
  participantId?: string,
  turnId?: string,
): Promise<unknown> {
  const response = await fetch(`${config.AI_SERVICE_URL}/quiz/generate`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-service-key": config.AI_SERVICE_API_KEY,
    },
    body: JSON.stringify({
      room_id: roomId,
      document_id: documentId,
      difficulty,
      participant_id: participantId,
      turn_id: turnId,
    }),
  });
  if (!response.ok) {
    const detail = await response.text();
    if (response.status === 404) {
      const readiness = await getDocumentIndexReadiness(roomId, documentId);
      throw new HttpError(
        409,
        "This PDF does not have indexed passages yet.",
        { documentStatus: readiness.status, chunkCount: readiness.chunkCount },
      );
    }
    throw new HttpError(response.status || 502, detail || "Quiz generator unavailable");
  }
  return generatedQuizSchema.parse(await response.json());
}

export async function getOwnedAttempt(
  attemptId: string,
  quizId: string,
  roomId: string,
  participantId: string,
) {
  const attempt = await prisma.quizAttempt.findUnique({
    where: {
      attemptId_quizId_roomId_participantId: {
        attemptId,
        quizId,
        roomId,
        participantId,
      },
    },
  });
  if (!attempt) throw new HttpError(404, "Quiz attempt not found");
  return attempt;
}

export async function getPendingQuizAttempt(roomId: string, participantId: string) {
  const attempt = await prisma.quizAttempt.findFirst({
    where: {
      roomId,
      participantId,
      status: { in: [QuizAttemptStatus.OFFERED, QuizAttemptStatus.IN_PROGRESS] },
    },
    orderBy: { createdAt: "desc" },
  });
  return attempt ? toClientAttempt(attempt) : null;
}

export function toClientAttempt(attempt: {
  attemptId: string;
  quizId: string;
  roomId: string;
  questionTurnId: string | null;
  mode: QuizMode;
  difficulty: string | null;
  status: QuizAttemptStatus;
  totalQuestions: number;
  attemptedCount: number;
  questions: unknown;
  scorePct: number | null;
  correctCount: number;
  answers: unknown;
}) {
  const questions = z.array(questionSchema).parse(attempt.questions);
  return {
    attemptId: attempt.attemptId,
    quizId: attempt.quizId,
    roomId: attempt.roomId,
    questionTurnId: attempt.questionTurnId,
    mode: attempt.mode === QuizMode.FOLLOWUP ? "followup" : "general",
    difficulty: attempt.difficulty,
    status: attempt.status.toLowerCase(),
    totalQuestions: attempt.totalQuestions,
    attemptedCount: attempt.attemptedCount,
    questions: questions.map(hiddenQuestion),
    scorePct: attempt.scorePct,
    correctCount: attempt.correctCount,
    answers: attempt.answers,
  };
}

export async function recordDocumentCoverage(
  roomId: string,
  participantId: string,
  rawSources: unknown,
): Promise<Array<{ documentId: string; ratio: number }>> {
  if (!Array.isArray(rawSources)) return [];
  const updates = new Map<string, { pages: Set<number>; totalPages: number }>();
  for (const rawSource of rawSources) {
    const parsed = sourceSchema.safeParse(rawSource);
    if (!parsed.success) continue;
    const source = parsed.data;
    const update = updates.get(source.document_id) ?? {
      pages: new Set<number>(),
      totalPages: source.total_pages,
    };
    update.pages.add(source.page);
    update.totalPages = Math.max(update.totalPages, source.total_pages);
    updates.set(source.document_id, update);
  }

  const thresholdReached: Array<{ documentId: string; ratio: number }> = [];
  for (const [documentId, update] of updates) {
    const threshold = await prisma.$transaction(async (transaction) => {
      await transaction.quizCoverage.upsert({
        where: {
          roomId_participantId_documentId: { roomId, participantId, documentId },
        },
        create: {
          roomId,
          participantId,
          documentId,
          totalPages: update.totalPages,
          coveredPages: [],
        },
        update: { totalPages: update.totalPages },
      });
      const [row] = await transaction.$queryRaw<Array<{
        coveredPages: unknown;
        totalPages: number;
        offeredAt: Date | null;
      }>>`
        SELECT "coveredPages", "totalPages", "offeredAt"
        FROM "QuizCoverage"
        WHERE "roomId" = ${roomId}
          AND "participantId" = ${participantId}
          AND "documentId" = ${documentId}
        FOR UPDATE
      `;
      const priorPages = Array.isArray(row.coveredPages)
        ? row.coveredPages.filter((page): page is number => typeof page === "number")
        : [];
      const coveredPages = [...new Set([...priorPages, ...update.pages])].sort((a, b) => a - b);
      const totalPages = Math.max(row.totalPages, update.totalPages);
      const ratio = documentCoverageRatio(coveredPages.length, totalPages);
      const offeredAt = shouldOfferCoverageQuiz(ratio, Boolean(row.offeredAt))
        ? new Date()
        : row.offeredAt;
      await transaction.quizCoverage.update({
        where: { roomId_participantId_documentId: { roomId, participantId, documentId } },
        data: { coveredPages, totalPages, offeredAt },
      });
      return offeredAt && !row.offeredAt ? ratio : 0;
    });
    if (threshold > 0) thresholdReached.push({ documentId, ratio: threshold });
  }
  return thresholdReached;
}

export async function declineQuizAttempt(
  attemptId: string,
  quizId: string,
  roomId: string,
  participantId: string,
) {
  const attempt = await getOwnedAttempt(attemptId, quizId, roomId, participantId);
  const nextStatus = nextQuizOfferStatus(attempt.status, "decline");
  if (!nextStatus) {
    throw new HttpError(409, "This quiz offer is no longer available");
  }
  const updated = await prisma.quizAttempt.updateMany({
    where: {
      attemptId,
      quizId,
      roomId,
      participantId,
      status: QuizAttemptStatus.OFFERED,
    },
    data: { status: nextStatus },
  });
  if (!updated.count) throw new HttpError(409, "This quiz offer is no longer available");
}

export async function acceptQuizAttempt(
  attemptId: string,
  quizId: string,
  roomId: string,
  participantId: string,
  questionCount?: number,
) {
  const attempt = await getOwnedAttempt(attemptId, quizId, roomId, participantId);
  const nextStatus = nextQuizOfferStatus(attempt.status, "accept");
  if (nextStatus) {
    const updateData: Prisma.QuizAttemptUpdateManyMutationInput = { status: nextStatus };
    if (questionCount !== undefined && attempt.mode === QuizMode.FOLLOWUP) {
      const questions = selectFollowupQuizQuestions(attempt.questions, questionCount);
      updateData.totalQuestions = questionCount;
      updateData.questions = questions;
    }
    const updated = await prisma.quizAttempt.updateMany({
      where: {
        attemptId,
        quizId,
        roomId,
        participantId,
        status: QuizAttemptStatus.OFFERED,
      },
      data: updateData,
    });
    if (updated.count) return getOwnedAttempt(attemptId, quizId, roomId, participantId);
    const latest = await getOwnedAttempt(attemptId, quizId, roomId, participantId);
    if (latest.status === QuizAttemptStatus.IN_PROGRESS) return latest;
    throw new HttpError(409, "This quiz attempt is already closed");
  }
  if (attempt.status !== QuizAttemptStatus.IN_PROGRESS) {
    throw new HttpError(409, "This quiz attempt is already closed");
  }
  return attempt;
}

export function selectFollowupQuizQuestions(rawQuestions: unknown, questionCount: number) {
  const questions = z.array(questionSchema).parse(rawQuestions);
  if (!Number.isInteger(questionCount) || questionCount < 1 || questionCount > 3) {
    throw new HttpError(400, "Choose between one and three quiz questions");
  }
  if (questionCount > questions.length) {
    throw new HttpError(400, "The quiz offer does not contain that many questions");
  }
  return questions.slice(0, questionCount);
}

export async function submitQuizAttempt(
  attemptId: string,
  quizId: string,
  roomId: string,
  participantId: string,
  answers: QuizAnswer[],
  status: "COMPLETED" | "EXITED_EARLY",
  scoreAttempted: boolean,
) {
  const attempt = await getOwnedAttempt(attemptId, quizId, roomId, participantId);
  if (attempt.status !== QuizAttemptStatus.IN_PROGRESS) {
    throw new HttpError(409, "This quiz attempt is already closed");
  }
  const questions = z.array(questionSchema).parse(attempt.questions);
  const parsedAnswers = z.array(z.object({
    questionIndex: z.number().int().min(0).max(9),
    selectedOption: optionSchema.nullable(),
  }).strict()).parse(answers);
  if (parsedAnswers.some((answer) => answer.questionIndex >= questions.length)) {
    throw new HttpError(400, "Answer references an unknown question");
  }
  if (new Set(parsedAnswers.map((answer) => answer.questionIndex)).size !== parsedAnswers.length) {
    throw new HttpError(400, "Each question may have only one submitted answer");
  }
  if (
    status === "EXITED_EARLY"
    && scoreAttempted
    && !parsedAnswers.some((answer) => answer.selectedOption !== null)
  ) {
    throw new HttpError(400, "Answer at least one question before scoring an early exit");
  }
  let graded: ReturnType<typeof gradeQuizAttempt>;
  try {
    graded = gradeQuizAttempt(questions, parsedAnswers, status, scoreAttempted);
  } catch (error) {
    throw new HttpError(400, error instanceof Error ? error.message : "Invalid quiz submission");
  }
  const saved = await prisma.$transaction(async (transaction) => {
    const updated = await transaction.quizAttempt.updateMany({
      where: {
        attemptId,
        quizId,
        roomId,
        participantId,
        status: QuizAttemptStatus.IN_PROGRESS,
      },
      data: {
        status,
        attemptedCount: graded.attemptedCount,
        correctCount: graded.correctCount,
        scorePct: graded.scorePct,
        answers: graded.answers,
      },
    });
    if (!updated.count) throw new HttpError(409, "This quiz attempt is already closed");
    const savedAttempt = await transaction.quizAttempt.findUniqueOrThrow({
      where: { attemptId },
    });
    const optionText = (option: string | null, options: string[]) => {
      if (option === null) return "Not answered";
      const optionIndex = ["A", "B", "C", "D"].indexOf(option);
      return `${option}. ${options[optionIndex]}`;
    };
    const reviewText = [
      `Your quiz review\n${scoreAttempted
        ? `Score: ${graded.correctCount}/${graded.attemptedCount} correct (${graded.scorePct ?? 0}%).`
        : "This attempt was not scored."}`,
      ...graded.review.map((answer) =>
        `Question ${answer.questionIndex + 1}: ${answer.question}\n`
        + `Your answer: ${optionText(answer.selectedOption, answer.options)}\n`
        + `Correct answer: ${optionText(answer.correctOption, answer.options)}\n`
        + `Explanation: ${answer.explanation}`,
      ),
    ].join("\n\n");
    const reviewMessage = await transaction.message.create({
      data: {
        roomId,
        userId: participantId,
        role: MessageRole.ASSISTANT,
        messageType: MessageType.QUIZ_REVIEW,
        questionTurnId: savedAttempt.questionTurnId,
        content: reviewText,
        metadata: {
          section: "Your quiz review",
          questionTurnId: savedAttempt.questionTurnId,
          quizId,
          attemptId,
          mode: savedAttempt.mode,
          status,
          scoreAttempted,
          attemptedCount: graded.attemptedCount,
          totalQuestions: questions.length,
          scorePct: graded.scorePct,
          correctCount: graded.correctCount,
          review: graded.review,
        },
      },
      include: { user: { select: { id: true, name: true } } },
    });
    return { attempt: savedAttempt, reviewMessage };
  });
  emitRoomEvent(roomId, "new-message", {
    ...saved.reviewMessage,
    message_type: saved.reviewMessage.messageType,
  });
  return {
    attempt: toClientAttempt(saved.attempt),
    review: graded.review,
    unscored: !scoreAttempted,
  };
}

export function canRequestDocumentQuiz(
  roomId: string,
  documentId: string,
) {
  return prisma.document.findFirst({
    where: { id: documentId, roomId },
    select: { id: true },
  });
}
