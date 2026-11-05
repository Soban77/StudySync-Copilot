import { createServer } from "node:http";
import { app } from "./app";
import { config } from "./config";
import { prisma } from "./db";
import { connectRedis } from "./redis";
import { createSocketServer } from "./sockets";
import { setRoomEmitter, setUserEmitter } from "./services/room-events";

async function start(): Promise<void> {
  await prisma.$connect();
  await connectRedis();
  const server = createServer(app);
  const io = await createSocketServer(server);
  setRoomEmitter((roomId, event, payload) => io.to(roomId).emit(event, payload));
  setUserEmitter((userId, event, payload) => io.to(`user:${userId}`).emit(event, payload));
  server.listen(config.API_PORT, () => console.log(`Study Copilot API listening on ${config.API_PORT}`));

  const shutdown = async () => {
    server.close();
    await io.close();
    await prisma.$disconnect();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

start().catch((error: unknown) => {
  console.error("API startup failed:", error);
  process.exit(1);
});
