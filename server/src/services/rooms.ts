import { MessageRole, MessageType, Prisma, RoomRole } from "@prisma/client";
import { prisma } from "../db";
import { HttpError } from "../middleware/errors";
import { emitRoomEvent } from "./room-events";

export async function listRooms(userId: string) {
  return prisma.membership.findMany({
    where: { userId },
    include: { room: { include: { _count: { select: { memberships: true } } } } },
    orderBy: { joinedAt: "desc" },
  });
}

export async function createRoom(userId: string, name: string, description?: string) {
  return prisma.room.create({
    data: {
      name,
      description,
      memberships: { create: { userId, role: RoomRole.ADMIN } },
    },
  });
}

export async function requireMembership(userId: string, roomId: string) {
  const membership = await prisma.membership.findUnique({ where: { userId_roomId: { userId, roomId } } });
  if (!membership) throw new HttpError(403, "You are not a member of this room");
  return membership;
}

export async function createRoomMessage(input: {
  roomId: string;
  userId: string | null;
  content: string;
  role: MessageRole;
  messageType: MessageType;
  questionTurnId?: string | null;
  metadata?: Prisma.InputJsonValue;
}) {
  const message = await prisma.message.create({
    data: {
      roomId: input.roomId,
      userId: input.userId,
      content: input.content,
      role: input.role,
      messageType: input.messageType,
      questionTurnId: input.questionTurnId ?? null,
      ...(input.metadata ? { metadata: input.metadata } : {}),
    },
    include: { user: { select: { id: true, name: true } } },
  });
  emitRoomEvent(input.roomId, "new-message", {
    ...message,
    message_type: message.messageType,
  });
  return message;
}

export async function roomMessages(userId: string, roomId: string) {
  await requireMembership(userId, roomId);
  const messages = await prisma.message.findMany({
    where: {
      roomId,
      OR: [
        { messageType: { not: "QUIZ" } },
        { userId },
      ],
    },
    include: { user: { select: { id: true, name: true } } },
    orderBy: [{ createdAt: "asc" }, { id: "asc" }],
  });
  return messages.map((message) => ({ ...message, message_type: message.messageType }));
}

export async function recentRoomMessagesForCheck(roomId: string) {
  return prisma.message.findMany({
    where: { roomId },
    select: {
      id: true,
      userId: true,
      role: true,
      messageType: true,
      questionTurnId: true,
      content: true,
      createdAt: true,
    },
    orderBy: [{ createdAt: "desc" }, { id: "desc" }],
    take: 50,
  });
}

export async function persistPeerCheckEvaluation(input: {
  roomId: string;
  respondentId: string;
  reply: string;
  result: Record<string, unknown>;
}) {
  const ownerId = input.result.check_owner_id;
  const questionTurnId = input.result.question_turn_id;
  if (typeof ownerId !== "string" || typeof questionTurnId !== "string") {
    throw new Error("Peer check evaluation is missing its owner or question turn.");
  }
  const status = typeof input.result.understanding_status === "string"
    ? input.result.understanding_status
    : "unsure";
  const feedback = typeof input.result.understanding_feedback === "string"
    ? input.result.understanding_feedback
    : "I couldn't assess that response just now.";
  const respondent = await prisma.user.findUnique({
    where: { id: input.respondentId },
    select: { id: true, name: true },
  });
  const owner = await prisma.user.findUnique({
    where: { id: ownerId },
    select: { id: true, name: true },
  });
  const baseMetadata: Prisma.InputJsonObject = {
    section: "Understanding check",
    stage: "peer_evaluation",
    questionTurnId,
    checkOwnerId: ownerId,
    respondentId: input.respondentId,
    respondentName: respondent?.name ?? "Room participant",
    understandingStatus: status,
    attemptCount: typeof input.result.attempt_count === "number" ? input.result.attempt_count : 0,
  };
  await createRoomMessage({
    roomId: input.roomId,
    userId: input.respondentId,
    role: MessageRole.USER,
    messageType: MessageType.UNDERSTANDING_CHECK,
    content: `Peer answer to ${owner?.name ?? "a participant"}'s understanding check\n${input.reply}`,
    questionTurnId,
    metadata: { ...baseMetadata, stage: "peer_reply" },
  });
  return createRoomMessage({
    roomId: input.roomId,
    userId: ownerId,
    role: MessageRole.ASSISTANT,
    messageType: MessageType.UNDERSTANDING_CHECK,
    content: `Peer answer review - ${respondent?.name ?? "Room participant"} - ${status}\n${feedback}`,
    questionTurnId,
    metadata: {
      ...baseMetadata,
      accuratePoints: Array.isArray(input.result.accurate_points) ? input.result.accurate_points : [],
      missingOrUnclear: Array.isArray(input.result.missing_or_unclear) ? input.result.missing_or_unclear : [],
      followUpNudge: typeof input.result.follow_up_nudge === "string" ? input.result.follow_up_nudge : null,
    },
  });
}

export async function persistOwnerCheckIntentResult(input: {
  roomId: string;
  participantId: string;
  reply: string;
  result: Record<string, unknown>;
}) {
  const questionTurnId = input.result.question_turn_id;
  if (typeof questionTurnId !== "string") {
    throw new Error("Understanding-check result is missing its question turn.");
  }
  const action = input.result.action === "understood_confirmation"
    ? "understood_confirmation"
    : "quiz_request";
  const attemptCount = typeof input.result.attempt_count === "number" ? input.result.attempt_count : 0;
  const metadata: Prisma.InputJsonObject = {
    section: "Understanding check",
    stage: action === "understood_confirmation" ? "confirmation" : "quiz_request",
    action,
    questionTurnId,
    checkOwnerId: input.participantId,
    attemptCount,
    status: action === "understood_confirmation" ? "resolved" : "pending",
  };
  await createRoomMessage({
    roomId: input.roomId,
    userId: input.participantId,
    role: MessageRole.USER,
    messageType: MessageType.UNDERSTANDING_CHECK,
    content: `${action === "understood_confirmation" ? "Understanding confirmed" : "Quiz request"}\n${input.reply}`,
    questionTurnId,
    metadata,
  });
  return createRoomMessage({
    roomId: input.roomId,
    userId: input.participantId,
    role: MessageRole.ASSISTANT,
    messageType: MessageType.UNDERSTANDING_CHECK,
    content: action === "understood_confirmation"
      ? "Great, glad the concept makes sense. Your follow-up quiz is ready."
      : "Your follow-up quiz is ready. Choose how many questions you want to try.",
    questionTurnId,
    metadata,
  });
}
