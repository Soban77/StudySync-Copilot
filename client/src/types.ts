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
export type DocumentUploadResult = {
  id: string;
  filename: string;
  mimeType: string;
  createdAt: string;
  similarDocumentId?: string | null;
  similarFilename?: string | null;
  overlapRatio?: number;
  duplicateStatus?: "none" | "warning" | "blocked";
  status: "ready";
  chunkCount: number;
};
export type DocumentIndexReadiness = {
  documentId: string;
  status: "indexing" | "ready" | "failed";
  chunkCount: number;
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
  source_doc_id?: string;
  page_anchor?: { document_id: string; filename: string; page: number };
};
export type QuizReviewItem = {
  questionIndex: number;
  question: string;
  options: string[];
  selectedOption: QuizOption | null;
  correctOption: QuizOption;
  correct: boolean;
  explanation: string;
  source_doc_id?: string;
  page_anchor?: { document_id: string; filename: string; page: number };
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

export type RecapTopic = {
  label: string;
  snippet: string;
  questionTurnId: string | null;
  questionTurnIds: string[];
  createdAt: string;
  explanationCount: number;
};
export type RecapSource = PageAnchor & { explanationCount: number; questionTurnIds: string[] };
export type RecapOpenCheck = {
  question_turn_id?: string | null;
  topic?: string | null;
  prompt?: string | null;
  attempt_count?: number;
  attempts?: number;
  created_at?: number | string | null;
  expires_at?: number | null;
};
export type RecapWeakSpot = {
  label: string;
  pages: string[];
  missedChecks: number;
  quizAttempts: number;
  averageQuizScore: number | null;
};
export type RoomRecap = {
  coveredTopics: RecapTopic[];
  sources: RecapSource[];
  documents: Array<{ id: string; filename: string; coveredPages: number }>;
  openChecks: RecapOpenCheck[];
  groupWeakSpots: RecapWeakSpot[];
  activity: { completedExplanations: number; completedQuizAttempts: number; activeDocuments: number };
  suggestedNext: Array<{ label: string; reason: string; questionTurnId?: string }>;
  roomNotes: string;
};
export type CatchUpRecap = Pick<RoomRecap, "coveredTopics" | "sources" | "suggestedNext"> & {
  summary: string;
  mode: "llm" | "deterministic";
  fallbackReason: "rate_limited" | "unavailable" | null;
};

export type UsageTotals = {
  calls: number;
  inputTokens: number;
  outputTokens: number;
  cachedTokens: number;
  reasoningTokens: number;
  estimatedUsd: number;
};
export type UsageBreakdown = UsageTotals & { stage: string };
export type UsageModelBreakdown = UsageTotals & { provider: string; model: string; pricingVersion: string | null };
export type UsageSummary = {
  totals: UsageTotals;
  routing: UsageTotals;
  generation: UsageTotals;
  stageBreakdown: UsageBreakdown[];
  modelBreakdown: UsageModelBreakdown[];
};
export type RoomUsage = {
  roomId: string;
  totals: UsageTotals;
  stageBreakdown: UsageBreakdown[];
  modelBreakdown: UsageModelBreakdown[];
};
export type RoomUsageRollup = UsageTotals & { roomId: string; roomName: string };
