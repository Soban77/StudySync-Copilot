export type User = { id: string; name: string; email?: string };
export type Room = { id: string; name: string; description?: string | null };
export type MessageType = "CHAT" | "PROMPT" | "RAG";
export type Message = {
  id: string;
  roomId: string;
  content: string;
  createdAt: string;
  role: "USER" | "ASSISTANT";
  messageType: MessageType;
  message_type?: MessageType;
  user: User | null;
};
