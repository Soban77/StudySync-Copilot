import { Router } from "express";
import { randomUUID } from "node:crypto";
import { MessageRole, MessageType, Prisma } from "@prisma/client";
import { z } from "zod";
import { requireAuth } from "../middleware/auth";
import { createRoomMessage, persistPeerCheckEvaluation, recentRoomMessagesForCheck, requireMembership } from "../services/rooms";
import { config } from "../config";
import { prisma } from "../db";
import { redis } from "../redis";
import { HttpError } from "../middleware/errors";
import { emitRoomEvent, emitUserEvent } from "../services/room-events";
import { messageTypeSchema } from "../schemas/message";
import { cleanupIncompleteAiUserTurn } from "../services/ai-turns";
import {
  closePendingQuizOffers,
  publishQuizOffer,
  recordDocumentCoverage,
} from "../services/quizzes";

export const aiRouter = Router();
aiRouter.use(requireAuth);

export function replyMessageType(
  requestedType: MessageType,
  event: { type?: string; intent?: string; message_type?: unknown },
): MessageType {
  return event.type === "token" && event.intent === "social_ack" && event.message_type === "CHAT"
    ? MessageType.CHAT
    : requestedType;
}

const askSchema = z.object({
  roomId: z.string().min(1).max(128),
  question: z.string().trim().min(1).max(4000),
  forceExplain: z.boolean().optional(),
  messageType: messageTypeSchema.optional(),
  message_type: messageTypeSchema.optional(),
});

export async function persistUnderstandingResult(
  roomId: string,
  userId: string,
  submittedReply: string,
  result: Record<string, unknown>,
  fallbackQuestionTurnId: string,
) {
  const questionTurnId = typeof result.question_turn_id === "string"
    ? result.question_turn_id
    : fallbackQuestionTurnId;
  const attemptCount = typeof result.attempt_count === "number" ? result.attempt_count : 0;
  const attemptsRemaining = typeof result.attempts_remaining === "number"
    ? result.attempts_remaining
    : Math.max(0, 3 - attemptCount);
  const action = typeof result.action === "string" ? result.action : "unknown";
  const crossQuestion = typeof result.cross_question === "string" ? result.cross_question : null;
  const status = typeof result.status === "string"
    ? result.status
    : typeof result.understanding_status === "string"
      ? result.understanding_status
      : null;
  const baseMetadata = {
    questionTurnId,
    action,
    attemptCount,
    attemptsRemaining,
    maximumAttempts: 3,
    status,
    crossQuestion,
  };
  const nonGradedAction = ["hint_request", "clarification", "quiz_request", "understood_confirmation", "reveal_answer"].includes(action);
  const standaloneClarification = action === "standalone_clarification";
  await createRoomMessage({
    roomId,
    userId,
    content: nonGradedAction
      ? `Understanding check · ${action.replaceAll("_", " ")}\n${submittedReply}`
      : `Understanding check · attempt ${attemptCount}/3\n${submittedReply}`,
    role: MessageRole.USER,
    messageType: standaloneClarification ? MessageType.CHAT : MessageType.UNDERSTANDING_CHECK,
    questionTurnId,
    metadata: {
      ...baseMetadata,
      section: "Understanding check",
      stage: standaloneClarification ? "standalone_clarification" : action === "quiz_request" ? "quiz_request" : action === "understood_confirmation" ? "confirmation" : action === "reveal_answer" ? "reveal_answer" : "student_reply",
    },
  });

  if (action === "clarification" && typeof result.private_answer === "string") {
    await createRoomMessage({
      roomId,
      userId,
      content: `Supplementary context\n${result.private_answer}`,
      role: MessageRole.ASSISTANT,
      messageType: MessageType.SUPPLEMENTARY_EXPLANATION,
      questionTurnId,
      metadata: {
        ...baseMetadata,
        section: "Supplementary context",
        stage: "clarification",
        sourceStatus: "supplementary_only",
      },
    });
  }

  if (action === "hint_request" && typeof result.private_answer === "string") {
    await createRoomMessage({
      roomId,
      userId,
      content: `Supplementary context · hint\n${result.private_answer}\n\nWhen you're ready, answer: ${crossQuestion ?? "the active understanding check"}`,
      role: MessageRole.ASSISTANT,
      messageType: MessageType.SUPPLEMENTARY_EXPLANATION,
      questionTurnId,
      metadata: {
        ...baseMetadata,
        section: "Supplementary context",
        stage: "hint_request",
        sourceStatus: "supplementary_only",
      },
    });
  }

  const feedback = typeof result.understanding_feedback === "string"
    ? result.understanding_feedback
    : typeof result.feedback === "string"
      ? result.feedback
      : null;
  const nudge = typeof result.follow_up_nudge === "string" ? result.follow_up_nudge : null;
  const assistantContent = action === "hint_request"
    ? null
    : action === "reveal_answer"
      ? String(result.private_answer ?? "The stored course context does not contain a reliable answer to this check.")
    : standaloneClarification
      ? String(result.private_answer ?? "What part would you like me to explain?")
    : action === "clarification"
      ? crossQuestion ? `Understanding check\nWhen ready, answer: ${crossQuestion}` : null
    : [
        `Understanding check · attempt ${attemptCount || 1}/3 · ${attemptsRemaining} tries remaining${status ? ` · ${status}` : ""}`,
        feedback,
        nudge,
        crossQuestion && action !== "answer" ? `Next question: ${crossQuestion}` : null,
      ].filter((part): part is string => Boolean(part)).join("\n");
  const renderedAssistantContent = action === "understood_confirmation"
    ? "Great, glad the concept makes sense. Your follow-up quiz is ready."
    : action === "quiz_request"
      ? "Your follow-up quiz is ready. Choose how many questions you want to try."
      : assistantContent;
  if (renderedAssistantContent) {
    await createRoomMessage({
      roomId,
      userId,
      content: renderedAssistantContent,
      role: MessageRole.ASSISTANT,
      messageType: standaloneClarification ? MessageType.CHAT : MessageType.UNDERSTANDING_CHECK,
      questionTurnId,
      metadata: {
        ...baseMetadata,
        section: "Understanding check",
        stage: action === "answer" ? "evaluation" : action,
        feedback,
        followUpNudge: nudge,
      },
    });
  }
  return questionTurnId;
}

aiRouter.post("/ask", async (req, res, next) => {
  let incompleteUserMessageId: string | undefined;
  let incompleteRoomId: string | undefined;
  let assistantTurnPersisted = false;
  try {
    const parsed = askSchema.safeParse(req.body);
    if (!parsed.success) {
      throw new HttpError(400, "A roomId and question of 1-4000 characters are required");
    }
    const { roomId, question } = parsed.data;
    incompleteRoomId = roomId;
    const newQuestionTurnId = randomUUID();
    const requestedType = parsed.data.message_type ?? parsed.data.messageType;
    if (requestedType !== undefined && requestedType !== MessageType.PROMPT && requestedType !== MessageType.RAG) {
      throw new HttpError(400, "AI questions must use messageType PROMPT or RAG");
    }
    const resolvedMessageType = requestedType === MessageType.PROMPT ? MessageType.PROMPT : MessageType.RAG;
    await requireMembership(req.user!.id, roomId);
    const now = Date.now();
    const windowKey = `ai-rate:${req.user!.id}`;
    const transaction = redis.multi();
    transaction.zRemRangeByScore(windowKey, 0, now - 60_000);
    transaction.zAdd(windowKey, { score: now, value: `${now}:${randomUUID()}` });
    transaction.zCard(windowKey);
    transaction.expire(windowKey, 60);
    const result = await transaction.exec();
    const requests = Number(result[2]);
    if (requests > 10) throw new HttpError(429, "AI request limit exceeded; try again in a minute");

    const recentRoomMessages = await recentRoomMessagesForCheck(roomId);
    const pendingCheck = await fetch(`${config.AI_SERVICE_URL}/evaluate-cross-question`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-service-key": config.AI_SERVICE_API_KEY,
      },
      body: JSON.stringify({
        room_id: roomId,
        participant_id: req.user!.id,
        turn_id: newQuestionTurnId,
        reply: question.trim(),
        recent_room_messages: recentRoomMessages,
      }),
    });
    if (pendingCheck.ok) {
      const result = await pendingCheck.json() as {
        action?: "none" | "answer" | "clarification" | "hint_request" | "reveal_answer" | "standalone_clarification" | "skipped" | "in_progress" | "persistence_error" | "peer_answer" | "understood_confirmation" | "quiz_request";
        handled?: boolean;
        [key: string]: unknown;
      };
      if (result.handled && result.action && result.action !== "none") {
        if (result.action === "peer_answer") {
          await persistPeerCheckEvaluation({
            roomId,
            respondentId: req.user!.id,
            reply: question.trim(),
            result,
          });
          const event = {
            ...result,
            type: "peer-answer-evaluation",
            requestId: randomUUID(),
            roomId,
            userId: req.user!.id,
          };
          res.setHeader("Content-Type", "text/event-stream");
          res.setHeader("Cache-Control", "no-cache, no-transform");
          res.setHeader("Connection", "keep-alive");
          res.write(`data: ${JSON.stringify(event)}\n\n`);
          res.write("data: [DONE]\n\n");
          res.end();
          return;
        }
        const generatedQuiz = result.quiz_offer;
        delete result.quiz_offer;
        const questionTurnId = await persistUnderstandingResult(
          roomId,
          req.user!.id,
          question.trim(),
          result,
          newQuestionTurnId,
        );
        if (["answer", "understood_confirmation", "quiz_request"].includes(result.action)
          && Boolean(generatedQuiz)) {
          try {
            result.quiz_offer = await publishQuizOffer(
              roomId,
              req.user!.id,
              generatedQuiz,
              "followup",
              questionTurnId,
            );
          } catch (error) {
            console.error("Could not save follow-up quiz offer:", error);
            result.quiz_offer_error = "Your answer was evaluated, but the quick quiz could not be saved.";
          }
        }
        console.info(
          "Claimed AI request through pending_check "
          + "(action=%s room_id=%s participant_id=%s)",
          result.action,
          roomId,
          req.user!.id,
        );
        const requestId = randomUUID();
        const eventType = result.action === "answer" || result.action === "understood_confirmation" || result.action === "reveal_answer"
          ? "understanding"
          : result.action === "clarification" || result.action === "hint_request"
            ? "cross-question-clarification"
            : result.action === "standalone_clarification" ? "token" : "cross-question-state";
        const event = {
          ...result,
          type: eventType,
          ...(result.action === "standalone_clarification" ? { text: result.private_answer } : {}),
          requestId,
          roomId,
          userId: req.user!.id,
          questionTurnId,
        };
        emitUserEvent(
          req.user!.id,
          result.action === "answer" || result.action === "understood_confirmation" || result.action === "reveal_answer"
            ? "understanding-feedback"
            : eventType,
          event,
        );
        res.setHeader("Content-Type", "text/event-stream");
        res.setHeader("Cache-Control", "no-cache, no-transform");
        res.setHeader("Connection", "keep-alive");
        res.write(`data: ${JSON.stringify(event)}\n\n`);
        res.write("data: [DONE]\n\n");
        res.end();
        return;
      }
      console.info(
        "No active pending_check; routing AI request to normal RAG "
        + "(room_id=%s participant_id=%s)",
        roomId,
        req.user!.id,
      );
    } else {
      console.error(
        "Could not route pending cross-question reply (status=%s):",
        pendingCheck.status,
        await pendingCheck.text(),
      );
      throw new HttpError(503, "The active understanding check could not be verified; please retry");
    }

    await closePendingQuizOffers(roomId, req.user!.id, newQuestionTurnId);
    const userMessage = await createRoomMessage({
      roomId,
      userId: req.user!.id,
      content: question.trim(),
      role: MessageRole.USER,
      messageType: resolvedMessageType,
      questionTurnId: newQuestionTurnId,
      metadata: { section: "RAG Query", questionTurnId: newQuestionTurnId },
    });
    incompleteUserMessageId = userMessage.id;
    const requestId = randomUUID();
    const response = await fetch(`${config.AI_SERVICE_URL}/ask`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-service-key": config.AI_SERVICE_API_KEY,
      },
      body: JSON.stringify({
        room_id: roomId,
        question: question.trim(),
        participant_id: req.user!.id,
        force_explain: parsed.data.forceExplain ?? false,
        question_turn_id: newQuestionTurnId,
        recent_room_messages: recentRoomMessages,
      }),
    });
    if (!response.ok || !response.body) {
      const detail = await response.text();
      throw new HttpError(response.status || 502, detail || "AI service unavailable");
    }
    emitRoomEvent(roomId, "ai-event", { type: "start", requestId, question: question.trim(), userId: req.user!.id, messageType: resolvedMessageType, message_type: resolvedMessageType });
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let answer = "";
    let failed = false;
    let quizOfferGenerated = false;
    let assistantMessageType: MessageType = resolvedMessageType;
    let socialAckResponse = false;
    let coverageSources: unknown[] = [];
    const learningMessages: Array<{
      content: string;
      messageType: MessageType;
      metadata: Prisma.InputJsonObject;
    }> = [];
    const processFrame = async (frame: string): Promise<string> => {
      const line = frame.split("\n").find((entry) => entry.startsWith("data: "));
      if (!line || line === "data: [DONE]") return frame;
      try {
        const event = JSON.parse(line.slice(6)) as {
          type?: string;
          intent?: string;
          message_type?: unknown;
          roomId?: string;
          text?: string;
          sources?: unknown;
          source_status?: string;
          beyond_pdf_explanation?: string | null;
          explanation_triggered?: boolean;
          trigger_reason?: string | null;
          explanation_error?: string;
          cross_question?: string | null;
          understanding_status?: "understood" | "partial_or_misconception" | "unsure";
          understanding_feedback?: string;
          follow_up_nudge?: string | null;
          private_answer?: string;
          attempt_count?: number;
          attempts_remaining?: number;
          loop_closed?: boolean;
          question_turn_id?: string;
          quiz_offer?: unknown;
        };
        assistantMessageType = replyMessageType(resolvedMessageType, event);
        socialAckResponse = event.type === "token" && event.intent === "social_ack" && assistantMessageType === MessageType.CHAT;
        const enrichedEvent = {
          ...event,
          questionTurnId: newQuestionTurnId,
          messageType: assistantMessageType,
          message_type: assistantMessageType,
        };
        let deliveredEvent = {
          ...enrichedEvent,
          requestId,
          ...(event.type === "explanation"
            || event.type === "understanding"
            || event.type === "cross-question-clarification"
            || event.type === "cross-question-state"
            ? { userId: req.user!.id }
            : {}),
          ...(event.type === "understanding"
            || event.type === "cross-question-clarification"
            || event.type === "cross-question-state"
            ? { roomId }
            : {}),
        };
        if (event.type === "token" && typeof event.text === "string") {
          answer += event.text;
          emitRoomEvent(roomId, "ai-token", { text: event.text, userId: req.user!.id, requestId, messageType: assistantMessageType, message_type: assistantMessageType });
        } else if (event.type === "sources") {
          if (Array.isArray(event.sources)) coverageSources = event.sources;
          emitRoomEvent(roomId, "ai-event", { ...enrichedEvent, requestId });
        } else if (event.type === "explanation") {
          if (typeof event.beyond_pdf_explanation === "string" && event.beyond_pdf_explanation.trim()) {
            learningMessages.push({
              content: `Supplementary context\n${event.beyond_pdf_explanation.trim()}`,
              messageType: MessageType.SUPPLEMENTARY_EXPLANATION,
              metadata: {
                section: "Supplementary context",
                questionTurnId: newQuestionTurnId,
                triggerReason: event.trigger_reason ?? null,
                sourceStatus: "supplementary_only",
              },
            });
          }
          if (typeof event.cross_question === "string" && event.cross_question.trim()) {
            learningMessages.push({
              content: `Understanding check\n${event.cross_question.trim()}`,
              messageType: MessageType.UNDERSTANDING_CHECK,
              metadata: {
                section: "Understanding check",
                questionTurnId: newQuestionTurnId,
                stage: "initial_question",
                attemptCount: 0,
                maximumAttempts: 3,
              },
            });
          }
          emitRoomEvent(roomId, "ai-event", deliveredEvent);
        } else if (event.type === "understanding") {
          learningMessages.push({
            content: `Understanding check · attempt ${event.attempt_count ?? 1}/3\n${event.understanding_feedback ?? ""}`,
            messageType: MessageType.UNDERSTANDING_CHECK,
            metadata: {
              section: "Understanding check",
              questionTurnId: newQuestionTurnId,
              stage: "evaluation",
              attemptCount: event.attempt_count ?? 1,
              status: event.understanding_status ?? null,
              followUpNudge: event.follow_up_nudge ?? null,
            },
          });
          emitUserEvent(req.user!.id, "understanding-feedback", deliveredEvent);
        } else if (event.type === "cross-question-clarification") {
          if (typeof event.private_answer === "string") {
            learningMessages.push({
              content: `Supplementary context\n${event.private_answer}`,
              messageType: MessageType.SUPPLEMENTARY_EXPLANATION,
              metadata: {
                section: "Supplementary context",
                questionTurnId: newQuestionTurnId,
                stage: "clarification",
                sourceStatus: "supplementary_only",
              },
            });
          }
          emitUserEvent(req.user!.id, "cross-question-clarification", deliveredEvent);
        } else if (event.type === "cross-question-state") {
          learningMessages.push({
            content: `Understanding check\n${event.cross_question ?? event.understanding_feedback ?? "The understanding check has been updated."}`,
            messageType: MessageType.UNDERSTANDING_CHECK,
            metadata: {
              section: "Understanding check",
              questionTurnId: newQuestionTurnId,
              stage: "state",
              attemptCount: event.attempt_count ?? 0,
              status: event.understanding_status ?? null,
            },
          });
          emitUserEvent(req.user!.id, "cross-question-state", deliveredEvent);
        } else if (event.type === "quiz-offer" && event.quiz_offer) {
          const quizMode = typeof event.quiz_offer === "object" && event.quiz_offer !== null
            ? (event.quiz_offer as { mode?: string }).mode
            : undefined;
          const offer = await publishQuizOffer(
            roomId,
            req.user!.id,
            event.quiz_offer,
            quizMode === "general" ? "requested" : "followup",
            newQuestionTurnId,
          );
          quizOfferGenerated = true;
          deliveredEvent = { ...deliveredEvent, quiz_offer: offer };
        } else if (event.type === "error") {
          failed = true;
          emitRoomEvent(roomId, "ai-event", { ...enrichedEvent, requestId });
        }
        return `data: ${JSON.stringify(deliveredEvent)}`;
      } catch {
        console.error("Could not parse AI service SSE event");
        return frame;
      }
    };
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          pending += decoder.decode();
          break;
        }
        pending += decoder.decode(value, { stream: true });
        const frames = pending.split("\n\n");
        pending = frames.pop() ?? "";
        for (const frame of frames) {
          res.write(`${await processFrame(frame)}\n\n`);
        }
      }
      if (pending) {
        res.write(await processFrame(pending));
      }
      const coverage = await recordDocumentCoverage(
        roomId,
        req.user!.id,
        coverageSources,
      );
      for (const reached of coverage) {
        emitUserEvent(req.user!.id, "quiz-offer", {
          roomId,
          userId: req.user!.id,
          documentId: reached.documentId,
          mode: "general",
          reason: "coverage",
          coverage: reached.ratio,
        });
      }
      if (answer.trim() && !failed) {
        if (quizOfferGenerated) assistantMessageType = MessageType.CHAT;
        const assistantMessage = await createRoomMessage({
          roomId,
          userId: req.user!.id,
          content: answer,
          role: MessageRole.ASSISTANT,
          messageType: assistantMessageType,
          questionTurnId: newQuestionTurnId,
          metadata: {
            section: quizOfferGenerated ? "Quiz generation" : socialAckResponse ? "Chat" : "RAG Query",
            ...(quizOfferGenerated ? { stage: "quiz_offer", sourceStatus: "quiz_generated" } : {}),
            questionTurnId: newQuestionTurnId,
            sources: coverageSources as Prisma.InputJsonArray,
            anchors: coverageSources as Prisma.InputJsonArray,
            sourceStatus: coverageSources.length ? "course_context" : "none",
          },
        });
        assistantTurnPersisted = true;
        for (const learningMessage of learningMessages) {
          await createRoomMessage({
            roomId,
            userId: req.user!.id,
            role: MessageRole.ASSISTANT,
            questionTurnId: newQuestionTurnId,
            ...learningMessage,
          });
        }
        try {
          if (assistantMessageType !== MessageType.RAG) {
            emitRoomEvent(roomId, "new-message", {
              ...assistantMessage,
              message_type: assistantMessage.messageType,
            });
            emitRoomEvent(roomId, "ai-event", { type: "complete", requestId, messageType: assistantMessageType, message_type: assistantMessageType });
            return;
          }
          const memoryResponse = await fetch(`${config.AI_SERVICE_URL}/record-turn`, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              "x-service-key": config.AI_SERVICE_API_KEY,
            },
            body: JSON.stringify({
              room_id: roomId,
              user: question.trim(),
              assistant: answer,
              participant_id: req.user!.id,
              question_turn_id: newQuestionTurnId,
            }),
          });
          if (!memoryResponse.ok) {
            console.error(
              "Could not update AI conversation memory:",
              await memoryResponse.text(),
            );
          }
        } catch (error) {
          console.error("Could not update AI conversation memory:", error);
        }
        emitRoomEvent(roomId, "new-message", { ...assistantMessage, message_type: assistantMessage.messageType });
        emitRoomEvent(roomId, "ai-event", { type: "complete", requestId, messageType: assistantMessageType, message_type: assistantMessageType });
      } else {
        throw new Error("AI answer stream ended without a completed assistant turn");
      }
    } catch (error) {
      console.error("AI answer stream failed:", error);
      if (incompleteUserMessageId) {
        try {
          if (await cleanupIncompleteAiUserTurn(roomId, incompleteUserMessageId, assistantTurnPersisted)) {
            incompleteUserMessageId = undefined;
          }
        } catch (cleanupError) {
          console.error("Could not remove incomplete AI user turn:", cleanupError);
        }
      }
      const event = { type: "error", requestId, text: "The AI answer stream was interrupted." };
      emitRoomEvent(roomId, "ai-event", event);
      if (!res.writableEnded && !res.destroyed) res.write(`data: ${JSON.stringify(event)}\n\n`);
    } finally {
      reader.releaseLock();
      res.end();
    }
  } catch (error) {
    if (incompleteUserMessageId && incompleteRoomId) {
      try {
        await cleanupIncompleteAiUserTurn(
          incompleteRoomId,
          incompleteUserMessageId,
          assistantTurnPersisted,
        );
      } catch (cleanupError) {
        console.error("Could not remove incomplete AI user turn:", cleanupError);
      }
    }
    next(error);
  }
});
