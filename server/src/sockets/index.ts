import { randomUUID } from "node:crypto";
import type { Server as HttpServer } from "node:http";
import jwt from "jsonwebtoken";
import { MessageType } from "@prisma/client";
import { Server, type Socket } from "socket.io";
import { createAdapter } from "@socket.io/redis-adapter";
import { z } from "zod";
import { config } from "../config";
import { prisma } from "../db";
import { redis } from "../redis";
import { emitUserEvent } from "../services/room-events";
import { persistOwnerCheckIntentResult, persistPeerCheckEvaluation, recentRoomMessagesForCheck, requireMembership } from "../services/rooms";
import { messageTypeSchema } from "../schemas/message";
import { publishQuizOffer } from "../services/quizzes";

const claimsSchema = z.object({ sub: z.string().min(1), email: z.string().email() });
const roomEventSchema = z.object({ roomId: z.string().min(1).max(128) });
const messageSchema = z.object({
  roomId: z.string().min(1).max(128),
  content: z.string().trim().min(1).max(4000),
  messageType: messageTypeSchema.optional(),
  message_type: messageTypeSchema.optional(),
}).transform(({ messageType, message_type, ...message }) => ({
  ...message,
  messageType: message_type ?? messageType ?? MessageType.CHAT,
}));
const notesSchema = z.object({ roomId: z.string().min(1).max(128), notes: z.string().max(20_000) });
const roomKey = (roomId: string) => `room:${roomId}:presence`;

export async function createSocketServer(server: HttpServer): Promise<Server> {
  const pubClient = redis;
  const subClient = pubClient.duplicate();
  subClient.on("error", (error) => console.error("Redis subscriber error:", error));
  await subClient.connect();
  const io = new Server(server, { cors: { origin: config.CLIENT_ORIGIN, credentials: true } });
  io.adapter(createAdapter(pubClient, subClient));

  io.use((socket, next) => {
    const token = socket.handshake.auth.token;
    if (typeof token !== "string" || !token.trim()) {
      const error = new Error("Authentication required.") as Error & {
        data: { code: string };
      };
      error.data = { code: "AUTHENTICATION_REQUIRED" };
      next(error);
      return;
    }

    try {
      const claims = claimsSchema.parse(jwt.verify(token, config.JWT_SECRET));
      socket.userId = claims.sub;
      socket.data.userId = claims.sub;
      socket.data.email = claims.email;
      socket.data.rooms = [];
      next();
    } catch (authError) {
      const expired = authError instanceof jwt.TokenExpiredError;
      const error = new Error(
        expired
          ? "Session expired. Please sign in again."
          : "Invalid session. Please sign in again.",
      ) as Error & { data: { code: string } };
      error.data = { code: expired ? "SESSION_EXPIRED" : "INVALID_TOKEN" };
      next(error);
    }
  });

  io.on("connection", (socket) => {
    socket.join(`user:${socket.data.userId}`);
    registerEvents(io, socket);
  });
  return io;
}

function registerEvents(io: Server, socket: Socket): void {
  socket.on("join-room", async (input: unknown, acknowledge?: (result: object) => void) => {
    const parsed = roomEventSchema.safeParse(input);
    if (!parsed.success) return acknowledge?.({ error: "Invalid room ID" });
    const { roomId } = parsed.data;
    try {
      await requireMembership(socket.data.userId, roomId);
      await socket.join(roomId);
      if (!socket.data.rooms.includes(roomId)) socket.data.rooms.push(roomId);
      const presenceKey = roomKey(roomId);
      await redis.sAdd(presenceKey, socket.data.userId);
      const members = await redis.sMembers(presenceKey);
      const payload = await Promise.all(members.map(async (id: string) => {
        const user = await prisma.user.findUnique({ where: { id }, select: { id: true, name: true } });
        return user;
      }));
      io.to(roomId).emit("room-users", payload.filter((user): user is NonNullable<typeof user> => user !== null));
      acknowledge?.({ ok: true });
    } catch (error) {
      console.error("Room join failed:", error);
      acknowledge?.({ error: "Unable to join room" });
    }
  });

  socket.on("leave-room", async (input: unknown) => {
    const parsed = roomEventSchema.safeParse(input);
    if (!parsed.success) return;
    const { roomId } = parsed.data;
    await socket.leave(roomId);
    socket.data.rooms = socket.data.rooms.filter((id: string) => id !== roomId);
    const remainingInRoom = await io.in(roomId).fetchSockets();
    if (!remainingInRoom.some((peer) => peer.data.userId === socket.data.userId)) {
      await redis.sRem(roomKey(roomId), socket.data.userId);
    }
    await broadcastPresence(io, roomId);
  });

  socket.on("send-message", async (input: unknown, acknowledge?: (result: object) => void) => {
    const parsed = messageSchema.safeParse(input);
    if (!parsed.success || !socket.data.rooms.includes(parsed.data.roomId)) {
      acknowledge?.({ error: "Invalid message or room not joined" });
      return;
    }
    try {
      await requireMembership(socket.data.userId, parsed.data.roomId);
      const handledPrivately = await evaluateCrossQuestionReply(
        parsed.data.roomId,
        socket.data.userId,
        parsed.data.content,
      );
      if (handledPrivately === "handled") {
        console.info(
          "Claimed message through pending_check (room_id=%s participant_id=%s)",
          parsed.data.roomId,
          socket.data.userId,
        );
        acknowledge?.({ ok: true, private: true });
        return;
      }
      if (handledPrivately === "unavailable") {
        acknowledge?.({ error: "The active understanding check could not be processed. Please retry." });
        return;
      }
      console.info(
        "Routing message to normal room chat (no active pending_check; room_id=%s participant_id=%s)",
        parsed.data.roomId,
        socket.data.userId,
      );
      const saved = await prisma.message.create({
        data: {
          roomId: parsed.data.roomId,
          userId: socket.data.userId,
          content: parsed.data.content,
          messageType: parsed.data.messageType,
        },
        include: { user: { select: { id: true, name: true } } },
      });
      io.to(saved.roomId).emit("new-message", { ...saved, message_type: saved.messageType });
      acknowledge?.({ ok: true, messageId: saved.id });
    } catch (error) {
      console.error("Message persistence failed:", error);
      acknowledge?.({ error: "Message could not be saved" });
    }
  });

  socket.on("typing", async (input: unknown) => {
    const parsed = roomEventSchema.safeParse(input);
    if (!parsed.success || !socket.data.rooms.includes(parsed.data.roomId)) return;
    const user = await prisma.user.findUnique({ where: { id: socket.data.userId }, select: { name: true } });
    socket.to(parsed.data.roomId).emit("typing", { userId: socket.data.userId, name: user?.name ?? "A student" });
  });

  socket.on("update-notes", async (input: unknown, acknowledge?: (result: object) => void) => {
    const parsed = notesSchema.safeParse(input);
    if (!parsed.success || !socket.data.rooms.includes(parsed.data.roomId)) {
      acknowledge?.({ error: "Invalid notes update or room not joined" });
      return;
    }
    try {
      await requireMembership(socket.data.userId, parsed.data.roomId);
      await prisma.room.update({ where: { id: parsed.data.roomId }, data: { notes: parsed.data.notes } });
      io.to(parsed.data.roomId).emit("room-notes", { notes: parsed.data.notes, userId: socket.data.userId });
      acknowledge?.({ ok: true });
    } catch (error) {
      console.error("Room notes update failed:", error);
      acknowledge?.({ error: "Notes could not be saved" });
    }
  });

  socket.on("disconnect", async () => {
    for (const roomId of socket.data.rooms) {
      const remaining = await io.in(roomId).fetchSockets();
      if (!remaining.some((peer) => peer.data.userId === socket.data.userId)) {
        await redis.sRem(roomKey(roomId), socket.data.userId);
      }
      await broadcastPresence(io, roomId);
    }
  });
}

async function evaluateCrossQuestionReply(
  roomId: string,
  participantId: string,
  reply: string,
): Promise<"handled" | "none" | "unavailable"> {
  try {
    const response = await fetch(`${config.AI_SERVICE_URL}/evaluate-cross-question`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-service-key": config.AI_SERVICE_API_KEY,
      },
      body: JSON.stringify({
        room_id: roomId,
        participant_id: participantId,
        reply,
        recent_room_messages: await recentRoomMessagesForCheck(roomId),
      }),
    });
    if (!response.ok) {
      console.error(
        "Could not evaluate cross-question reply (status=%s):",
        response.status,
        await response.text(),
      );
      return "unavailable";
    }

    const result = await response.json() as {
      action?: "none" | "answer" | "clarification" | "skipped" | "in_progress" | "persistence_error" | "peer_answer" | "understood_confirmation" | "quiz_request";
      handled?: boolean;
      evaluated: boolean;
      understanding_status?: "understood" | "partial_or_misconception" | "unsure";
      understanding_feedback?: string;
      follow_up_nudge?: string | null;
      quiz_offer?: unknown;
      quiz_offer_error?: string;
      cross_question?: string;
      private_answer?: string;
      attempt_count?: number;
      attempts_remaining?: number;
      loop_closed?: boolean;
      last_gap_summary?: string | null;
    };
    if (!result.handled || result.action === "none") return "none";
    if (result.action === "peer_answer") {
      await persistPeerCheckEvaluation({
        roomId,
        respondentId: participantId,
        reply,
        result: result as Record<string, unknown>,
      });
      return "handled";
    }
    if (result.action === "understood_confirmation" || result.action === "quiz_request") {
      await persistOwnerCheckIntentResult({ roomId, participantId, reply, result });
    }
    const generatedQuiz = result.quiz_offer;
    delete result.quiz_offer;
    if (result.action && ["answer", "understood_confirmation", "quiz_request"].includes(result.action) && generatedQuiz) {
      try {
        result.quiz_offer = await publishQuizOffer(
          roomId,
          participantId,
          generatedQuiz,
          "followup",
        );
      } catch (error) {
        console.error("Could not save follow-up quiz offer:", error);
        result.quiz_offer_error = "Your answer was evaluated, but the quick quiz could not be saved.";
      }
    }
    const event = {
      ...result,
      requestId: randomUUID(),
      roomId,
      userId: participantId,
    };
    if (result.action === "clarification") {
      emitUserEvent(participantId, "cross-question-clarification", event);
    } else if (result.action === "answer" || result.action === "understood_confirmation") {
      emitUserEvent(participantId, "understanding-feedback", event);
    } else {
      emitUserEvent(participantId, "cross-question-state", event);
    }
    return "handled";
  } catch (error) {
    console.error("Could not evaluate cross-question reply:", error);
    return "unavailable";
  }
}

async function broadcastPresence(io: Server, roomId: string): Promise<void> {
  const ids = await redis.sMembers(roomKey(roomId));
  const users = await Promise.all(ids.map((id: string) => prisma.user.findUnique({ where: { id }, select: { id: true, name: true } })));
  io.to(roomId).emit("room-users", users.filter((user): user is NonNullable<typeof user> => user !== null));
}
