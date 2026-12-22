import dotenv from "dotenv";
import path from "node:path";
import { z } from "zod";

dotenv.config({ path: path.resolve(__dirname, "../.env"), override: true });
console.info(
  `[config] JWT_SECRET detected: ${Boolean(process.env.JWT_SECRET)} (length: ${process.env.JWT_SECRET?.length ?? 0}); ` +
    `AI_SERVICE_API_KEY detected: ${Boolean(process.env.AI_SERVICE_API_KEY)} (length: ${process.env.AI_SERVICE_API_KEY?.length ?? 0})`,
);

const configSchema = z.object({
  DATABASE_URL: z.string().url(),
  JWT_SECRET: z.string().min(32),
  REDIS_URL: z.string().url(),
  AI_SERVICE_URL: z.string().url(),
  AI_SERVICE_API_KEY: z.string().min(16),
  CLIENT_ORIGIN: z.string().url(),
  API_PORT: z.coerce.number().int().positive().default(4000),
  ADMIN_EMAILS: z.string().optional().default(""),
});

const parsed = configSchema.parse(process.env);
export const config = {
  ...parsed,
  ADMIN_EMAILS: parseAdminEmails(parsed.ADMIN_EMAILS),
};

export function parseAdminEmails(value: string | undefined): Set<string> {
  return new Set((value ?? "").split(",").map((email) => email.trim().toLowerCase()).filter(Boolean));
}

export function isAdminEmail(email: string | null | undefined): boolean {
  return Boolean(email && config.ADMIN_EMAILS.has(email.trim().toLowerCase()));
}
