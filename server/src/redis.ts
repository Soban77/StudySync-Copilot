import { createClient } from "redis";
import { config } from "./config";

export const redis = createClient({ url: config.REDIS_URL });
redis.on("error", (error) => console.error("Redis client error:", error));

export async function connectRedis(): Promise<void> {
  if (!redis.isOpen) await redis.connect();
}
