export type User = { id: string; name: string; email?: string };
export type Room = { id: string; name: string; description?: string | null };
export type MessageType =
  | "CHAT"
  | "PROMPT"
  | "RAG"
  | "QUIZ"
  | "SUPPLEMENTARY_EXPLANATION"
  | "UNDERSTANDING_CHECK"
  | "QUIZ_REVIEW";
export type PageAnchor = {
  anchor_id?: string;
  document_id?: string;
  filename: string;
  page: number;
  total_pages?: number;
  section?: string;
  snippet?: string;
};
export type Message = {
  id: string;
  roomId: string;
  content: string;
  createdAt: string;
  role: "USER" | "ASSISTANT";
  messageType: MessageType;
  message_type?: MessageType;
  questionTurnId?: string | null;
  metadata?: Record<string, unknown> | null;
  user: User | null;
};

export type QuizOption = "A" | "B" | "C" | "D";
export type QuizQuestion = {
  question: string;
  options: string[];
  beyond_pdf?: boolean;
};
export type QuizReviewItem = {
  questionIndex: number;
  question: string;
  options: string[];
  selectedOption: QuizOption | null;
  correctOption: QuizOption;
  correct: boolean;
  explanation: string;
};
export type QuizAttempt = {
  attemptId: string;
  quizId: string;
  roomId: string;
  questionTurnId: string | null;
  mode: "followup" | "general";
  difficulty: string | null;
  status: string;
  totalQuestions: number;
  attemptedCount: number;
  questions: QuizQuestion[];
  scorePct: number | null;
  correctCount: number;
};
export type QuizOffer = {
  roomId: string;
  userId: string;
  mode: "followup" | "general";
  reason: "followup" | "coverage" | "requested";
  difficulty?: "followup" | "easy" | "medium" | "hard";
  totalQuestions?: number;
  attemptId?: string;
  quizId?: string;
  documentId?: string;
  coverage?: number;
};
