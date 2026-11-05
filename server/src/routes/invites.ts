import { InviteStatus, RoomRole } from "@prisma/client";
import { Router } from "express";
import { prisma } from "../db";
import { requireAuth } from "../middleware/auth";
import { HttpError } from "../middleware/errors";
import { emitRoomEvent } from "../services/room-events";

export const invitesRouter = Router();
invitesRouter.use(requireAuth);

invitesRouter.get("/", async (req, res, next) => {
  try {
    const invites = await prisma.roomInvite.findMany({
      where: { userId: req.user!.id, status: InviteStatus.PENDING },
      include: {
        room: { select: { id: true, name: true, description: true } },
        invitedBy: { select: { id: true, name: true, email: true } },
      },
      orderBy: { createdAt: "desc" },
    });
    res.json(invites);
  } catch (error) {
    next(error);
  }
});

invitesRouter.post("/:inviteId/accept", async (req, res, next) => {
  try {
    const inviteId = req.params.inviteId;
    const accepted = await prisma.$transaction(async (transaction) => {
      const invite = await transaction.roomInvite.findFirst({
        where: { id: inviteId, userId: req.user!.id, status: InviteStatus.PENDING },
        include: { room: { select: { id: true, name: true, description: true } } },
      });
      if (!invite) throw new HttpError(404, "Invitation not found or no longer pending");

      const result = await transaction.roomInvite.updateMany({
        where: { id: invite.id, userId: req.user!.id, status: InviteStatus.PENDING },
        data: { status: InviteStatus.ACCEPTED },
      });
      if (result.count !== 1) throw new HttpError(409, "This invitation has already been accepted");

      const membership = await transaction.membership.upsert({
        where: { userId_roomId: { userId: req.user!.id, roomId: invite.roomId } },
        update: {},
        create: { userId: req.user!.id, roomId: invite.roomId, role: RoomRole.STUDENT },
      });
      return { room: invite.room, membership };
    });

    emitRoomEvent(accepted.room.id, "room-membership-changed", {
      userId: req.user!.id,
      action: "joined",
    });
    res.json({ room: accepted.room, role: accepted.membership.role });
  } catch (error) {
    next(error);
  }
});
