import { Router } from "express";
import { randomUUID } from "node:crypto";
import { MessageRole, MessageType } from "@prisma/client";
import { z } from "zod";
import { requireAuth } from "../middleware/auth";
import { requireMembership } from "../services/rooms";
import { config } from "../config";
import { prisma } from "../db";
import { redis } from "../redis";
import { HttpError } from "../middleware/errors";
import { emitRoomEvent } from "../services/room-events";
import { messageTypeSchema } from "../schemas/message";

export const aiRouter = Router();
aiRouter.use(requireAuth);
const askSchema = z.object({
  roomId: z.string().min(1).max(128),
  question: z.string().trim().min(1).max(4000),
  messageType: messageTypeSchema.optional(),
  message_type: messageTypeSchema.optional(),
});

aiRouter.post("/ask", async (req, res, next) => {
  try {
    const parsed = askSchema.safeParse(req.body);
    if (!parsed.success) {
      throw new HttpError(400, "A roomId and question of 1-4000 characters are required");
    }
    const { roomId, question } = parsed.data;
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

    const userMessage = await prisma.message.create({
      data: { roomId, userId: req.user!.id, content: question.trim(), role: MessageRole.USER, messageType: resolvedMessageType },
      include: { user: { select: { id: true, name: true } } },
    });
    emitRoomEvent(roomId, "new-message", { ...userMessage, message_type: userMessage.messageType });
    const requestId = randomUUID();
    const response = await fetch(`${config.AI_SERVICE_URL}/ask`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-service-key": config.AI_SERVICE_API_KEY,
      },
      body: JSON.stringify({ room_id: roomId, question: question.trim() }),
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
    const processFrame = (frame: string): string => {
      const line = frame.split("\n").find((entry) => entry.startsWith("data: "));
      if (!line || line === "data: [DONE]") return frame;
      try {
        const event = JSON.parse(line.slice(6)) as { type?: string; text?: string; sources?: unknown };
        const enrichedEvent = { ...event, messageType: resolvedMessageType, message_type: resolvedMessageType };
        if (event.type === "token" && typeof event.text === "string") {
          answer += event.text;
          emitRoomEvent(roomId, "ai-token", { text: event.text, userId: req.user!.id, requestId, messageType: resolvedMessageType, message_type: resolvedMessageType });
        } else if (event.type === "sources") {
          emitRoomEvent(roomId, "ai-event", { ...enrichedEvent, requestId });
        } else if (event.type === "error") {
          failed = true;
          emitRoomEvent(roomId, "ai-event", { ...enrichedEvent, requestId });
        }
        return `data: ${JSON.stringify(enrichedEvent)}`;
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
          res.write(`${processFrame(frame)}\n\n`);
        }
      }
      if (pending) {
        res.write(processFrame(pending));
      }
      if (answer.trim() && !failed) {
        const assistantMessage = await prisma.message.create({
          data: { roomId, content: answer, role: MessageRole.ASSISTANT, messageType: resolvedMessageType },
          include: { user: { select: { id: true, name: true } } },
        });
        emitRoomEvent(roomId, "new-message", { ...assistantMessage, message_type: assistantMessage.messageType });
        emitRoomEvent(roomId, "ai-event", { type: "complete", requestId, messageType: resolvedMessageType, message_type: resolvedMessageType });
      } else if (!failed) {
        emitRoomEvent(roomId, "ai-event", { type: "complete", requestId, messageType: resolvedMessageType, message_type: resolvedMessageType });
      }
    } catch (error) {
      console.error("AI answer stream failed:", error);
      const event = { type: "error", requestId, text: "The AI answer stream was interrupted." };
      emitRoomEvent(roomId, "ai-event", event);
      if (!res.writableEnded) res.write(`data: ${JSON.stringify(event)}\n\n`);
    } finally {
      reader.releaseLock();
      res.end();
    }
  } catch (error) {
    next(error);
  }
});
