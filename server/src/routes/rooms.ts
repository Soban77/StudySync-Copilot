import { Router } from "express";
import { Prisma, RoomRole } from "@prisma/client";
import { z } from "zod";
import { config } from "../config";
import { prisma } from "../db";
import { requireAuth, require_admin } from "../middleware/auth";
import { HttpError } from "../middleware/errors";
import { createRoom, listRooms, requireMembership, roomMessages } from "../services/rooms";
import { emitRoomEvent, emitUserEvent } from "../services/room-events";
import { getRoomRecap, requestAiRecapSummary, summarizeCatchUp } from "../services/recap";
import { getDocumentIndexReadiness } from "../services/quizzes";
import { getRoomUsage } from "../services/usage";

export const roomsRouter = Router();
roomsRouter.use(requireAuth);

roomsRouter.get("/", async (req, res, next) => {
  try {
    res.json(await listRooms(req.user!.id));
  } catch (error) {
    next(error);
  }
});

roomsRouter.post("/", async (req, res, next) => {
  try {
    const input = z.object({
      name: z.string().trim().min(2).max(80),
      description: z.string().trim().max(500).optional(),
    }).parse(req.body);
    res.status(201).json(await createRoom(req.user!.id, input.name, input.description));
  } catch (error) {
    next(error);
  }
});

roomsRouter.post("/:roomId/invite", async (req, res, next) => {
  try {
    const { email } = z.object({ email: z.string().trim().email().max(254) }).parse(req.body);
    const membership = await requireMembership(req.user!.id, req.params.roomId);
    if (membership.role !== RoomRole.ADMIN) throw new HttpError(403, "Only room admins can invite users");

    const target = await prisma.user.findFirst({
      where: { email: { equals: email.toLowerCase(), mode: "insensitive" } },
      select: { id: true, email: true, name: true },
    });
    if (!target) throw new HttpError(404, "No registered user found with that email");
    if (target.id === req.user!.id) throw new HttpError(400, "You are already a member of this room");

    const existingMembership = await prisma.membership.findUnique({
      where: { userId_roomId: { userId: target.id, roomId: req.params.roomId } },
    });
    if (existingMembership) throw new HttpError(409, "This user is already a member of the room");

    let invite;
    try {
      invite = await prisma.roomInvite.create({
        data: {
          roomId: req.params.roomId,
          userId: target.id,
          invitedById: req.user!.id,
        },
        include: {
          room: { select: { id: true, name: true, description: true } },
          invitedBy: { select: { id: true, name: true, email: true } },
        },
      });
    } catch (error) {
      if (error instanceof Prisma.PrismaClientKnownRequestError && error.code === "P2002") {
        throw new HttpError(409, "An active invitation already exists for this user");
      }
      throw error;
    }

    emitUserEvent(target.id, "invite-received", invite);
    res.status(201).json({ invite });
  } catch (error) {
    next(error);
  }
});

roomsRouter.post("/join", async (req, res, next) => {
  try {
    const { roomId } = z.object({ roomId: z.string().min(1) }).parse(req.body);
    const room = await prisma.room.findUnique({ where: { id: roomId } });
    if (!room) throw new HttpError(404, "Room not found");
    await prisma.membership.upsert({
      where: { userId_roomId: { userId: req.user!.id, roomId } },
      update: {},
      create: { userId: req.user!.id, roomId },
    });
    res.json(room);
  } catch (error) {
    next(error);
  }
});

roomsRouter.get("/:roomId/documents", async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    const documents = await prisma.document.findMany({
      where: { roomId: req.params.roomId },
      select: { id: true, filename: true, mimeType: true, createdAt: true },
      orderBy: { createdAt: "desc" },
    });
    const withReadiness = await Promise.all(documents.map(async (document) => {
      try {
        return { ...document, ...await getDocumentIndexReadiness(req.params.roomId, document.id) };
      } catch {
        return { ...document, documentId: document.id, status: "indexing" as const, chunkCount: 0 };
      }
    }));
    res.json(withReadiness);
  } catch (error) {
    next(error);
  }
});

roomsRouter.get("/:roomId/notes", async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    const room = await prisma.room.findUnique({
      where: { id: req.params.roomId },
      select: { notes: true },
    });
    if (!room) throw new HttpError(404, "Room not found");
    res.json({ notes: room.notes });
  } catch (error) {
    next(error);
  }
});

roomsRouter.patch("/:roomId/notes", async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    const { notes } = z.object({ notes: z.string().max(20_000) }).parse(req.body);
    const room = await prisma.room.update({
      where: { id: req.params.roomId },
      data: { notes },
      select: { notes: true },
    });
    res.json(room);
  } catch (error) {
    next(error);
  }
});

roomsRouter.get("/:roomId/messages", async (req, res, next) => {
  try {
    res.json(await roomMessages(req.user!.id, req.params.roomId));
  } catch (error) {
    next(error);
  }
});

roomsRouter.get("/:roomId/recap", async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    res.json(await getRoomRecap(req.params.roomId, req.user!.id));
  } catch (error) {
    next(error);
  }
});

roomsRouter.get("/:roomId/usage", require_admin, async (req, res, next) => {
  try {
    res.json(await getRoomUsage(req.params.roomId));
  } catch (error) {
    next(error);
  }
});

roomsRouter.post("/:roomId/recap/catch-me-up", async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    const recap = await getRoomRecap(req.params.roomId, req.user!.id);
    res.json(await summarizeCatchUp(recap, requestAiRecapSummary, {
      roomId: req.params.roomId,
      participantId: req.user!.id,
    }));
  } catch (error) {
    next(error);
  }
});

roomsRouter.delete("/:roomId/messages", async (req, res, next) => {
  try {
    const membership = await requireMembership(req.user!.id, req.params.roomId);
    if (membership.role !== RoomRole.ADMIN) throw new HttpError(403, "Only room admins can clear chat history");
    const response = await fetch(`${config.AI_SERVICE_URL}/clear-memory`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-service-key": config.AI_SERVICE_API_KEY },
      body: JSON.stringify({ room_id: req.params.roomId }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new HttpError(response.status || 502, detail || "Room conversation memory could not be cleared");
    }
    await prisma.message.deleteMany({ where: { roomId: req.params.roomId } });
    emitRoomEvent(req.params.roomId, "room-messages-cleared", {});
    res.status(204).end();
  } catch (error) {
    next(error);
  }
});

roomsRouter.delete("/:roomId/membership", async (req, res, next) => {
  try {
    const membership = await requireMembership(req.user!.id, req.params.roomId);
    if (membership.role === RoomRole.ADMIN) {
      throw new HttpError(403, "Room admins must delete the room instead of leaving it");
    }
    await prisma.membership.delete({ where: { userId_roomId: { userId: req.user!.id, roomId: req.params.roomId } } });
    emitRoomEvent(req.params.roomId, "room-membership-changed", { userId: req.user!.id, action: "left" });
    res.status(204).end();
  } catch (error) {
    next(error);
  }
});

roomsRouter.delete("/:roomId", async (req, res, next) => {
  try {
    const membership = await requireMembership(req.user!.id, req.params.roomId);
    if (membership.role !== RoomRole.ADMIN) throw new HttpError(403, "Only room admins can delete this room");
    const response = await fetch(`${config.AI_SERVICE_URL}/delete-room`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-service-key": config.AI_SERVICE_API_KEY },
      body: JSON.stringify({ room_id: req.params.roomId }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new HttpError(response.status || 502, detail || "Room materials could not be removed");
    }
    await prisma.room.delete({ where: { id: req.params.roomId } });
    emitRoomEvent(req.params.roomId, "room-deleted", { roomId: req.params.roomId });
    res.status(204).end();
  } catch (error) {
    next(error);
  }
});
