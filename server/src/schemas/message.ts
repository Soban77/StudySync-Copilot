import { MessageType } from "@prisma/client";
import { z } from "zod";

export const messageTypeSchema = z
  .enum(["CHAT", "PROMPT", "RAG", "chat", "prompt", "rag"])
  .transform((value) => {
    switch (value.toUpperCase()) {
      case "CHAT":
        return MessageType.CHAT;
      case "PROMPT":
        return MessageType.PROMPT;
      case "RAG":
        return MessageType.RAG;
      default:
        return MessageType.CHAT;
    }
  });
