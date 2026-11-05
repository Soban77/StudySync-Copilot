import type { RoomRole } from "@prisma/client";

declare global {
  namespace Express {
    interface Request {
      user?: { id: string; email: string };
    }
  }
}

declare module "socket.io" {
  interface SocketData {
    userId: string;
    email: string;
    rooms: string[];
  }

  interface Socket {
    userId: string;
  }
}

export type AuthenticatedMembership = { role: RoomRole };
