import { RoomRole } from "@prisma/client";
import { prisma } from "../db";
import { HttpError } from "../middleware/errors";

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

export async function roomMessages(userId: string, roomId: string) {
  await requireMembership(userId, roomId);
  const messages = await prisma.message.findMany({
    where: { roomId },
    include: { user: { select: { id: true, name: true } } },
    orderBy: [{ createdAt: "asc" }, { id: "asc" }],
  });
  return messages.map((message) => ({ ...message, message_type: message.messageType }));
}
