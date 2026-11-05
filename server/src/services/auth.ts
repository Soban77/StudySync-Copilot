import bcrypt from "bcryptjs";
import jwt from "jsonwebtoken";
import { z } from "zod";
import { prisma } from "../db";
import { config } from "../config";
import { HttpError } from "../middleware/errors";

const credentialsSchema = z.object({
  email: z.string().email().max(254).transform((email) => email.toLowerCase()),
  password: z.string().min(8).max(128),
  name: z.string().trim().min(1).max(80).optional(),
});

function issueToken(user: { id: string; email: string }): string {
  return jwt.sign({ email: user.email }, config.JWT_SECRET, { subject: user.id, expiresIn: "12h" });
}

export async function signUp(input: unknown) {
  const data = credentialsSchema.extend({ name: z.string().trim().min(1).max(80) }).parse(input);
  const exists = await prisma.user.findUnique({ where: { email: data.email } });
  if (exists) throw new HttpError(409, "An account with this email already exists");

  const passwordHash = await bcrypt.hash(data.password, 12);
  const user = await prisma.user.create({
    data: { email: data.email, name: data.name, passwordHash },
    select: { id: true, email: true, name: true },
  });
  return { user, token: issueToken(user) };
}

export async function signIn(input: unknown) {
  const data = credentialsSchema.omit({ name: true }).parse(input);
  const user = await prisma.user.findUnique({ where: { email: data.email } });
  if (!user || !(await bcrypt.compare(data.password, user.passwordHash))) {
    throw new HttpError(401, "Email or password is incorrect");
  }
  return {
    user: { id: user.id, email: user.email, name: user.name },
    token: issueToken(user),
  };
}
