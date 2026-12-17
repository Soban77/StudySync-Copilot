import { prisma } from "../db";
import { emitRoomEvent } from "./room-events";

/** Remove a user turn that never received a persisted assistant response. */
export async function cleanupIncompleteAiUserTurn(
  roomId: string,
  messageId: string,
  assistantTurnPersisted: boolean,
): Promise<boolean> {
  if (assistantTurnPersisted) return false;
  await prisma.message.delete({ where: { id: messageId } });
  emitRoomEvent(roomId, "message-removed", { roomId, messageId });
  return true;
}
