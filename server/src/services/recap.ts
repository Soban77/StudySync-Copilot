import { MessageType, QuizAttemptStatus } from "@prisma/client";
import { config } from "../config";
import { prisma } from "../db";

type Anchor = {
  document_id?: string;
  filename: string;
  page: number;
  total_pages?: number;
  section?: string;
  snippet?: string;
  anchor_id?: string;
};
type OpenCheck = {
  question_turn_id?: string | null;
  topic?: string | null;
  prompt?: string | null;
  attempt_count?: number;
  attempts?: number;
  created_at?: number | string | null;
  expires_at?: number | null;
};
type WeakSpot = {
  label: string;
  pages: string[];
  missedChecks: number;
  quizAttempts: number;
  averageQuizScore: number | null;
};

const asObject = (value: unknown): Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const asArray = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const cleanText = (value: unknown): string => typeof value === "string" ? value.trim() : "";
const compact = (value: string, limit = 240): string => {
  const normalized = value.replace(/\s+/g, " ").trim();
  return normalized.length > limit ? `${normalized.slice(0, limit - 1).trimEnd()}…` : normalized;
};

function firstSentences(content: string): string {
  const withoutPrefix = content.replace(/^(Supplementary context|Understanding check)(?:\s*·[^\n]*)?\s*/i, "");
  const sentences = withoutPrefix.match(/[^.!?]+[.!?]+|[^.!?]+$/g) ?? [withoutPrefix];
  return compact(sentences.slice(0, 2).join(" "), 340);
}

function anchorsFor(metadata: Record<string, unknown>): Anchor[] {
  const raw = Array.isArray(metadata.anchors) ? metadata.anchors : metadata.sources;
  return asArray(raw).filter((value): value is Anchor => {
    const anchor = asObject(value);
    return typeof anchor.filename === "string" && typeof anchor.page === "number";
  });
}

function anchorKey(anchor: Anchor): string {
  return [anchor.document_id || anchor.filename, anchor.page, anchor.section || ""].join("|");
}

function parseAnswers(value: unknown): Array<{ questionIndex: number; selectedOption: string | null }> {
  return asArray(value).flatMap((item) => {
    const row = asObject(item);
    return typeof row.questionIndex === "number"
      ? [{ questionIndex: row.questionIndex, selectedOption: typeof row.selectedOption === "string" ? row.selectedOption : null }]
      : [];
  });
}

export function buildRecapData(input: {
  messages: Array<Record<string, unknown>>;
  documents: Array<Record<string, unknown>>;
  quizAttempts: Array<Record<string, unknown>>;
  openChecks: OpenCheck[];
  roomNotes?: string;
}) {
  const explanations = input.messages.filter((message) =>
    message.messageType === MessageType.RAG || message.messageType === MessageType.SUPPLEMENTARY_EXPLANATION,
  );
  const turnLabels = new Map<string, string>();
  for (const message of input.messages) {
    const metadata = asObject(message.metadata);
    if (metadata.stage === "initial_question" && typeof message.questionTurnId === "string") {
      turnLabels.set(message.questionTurnId, compact(cleanText(message.content).replace(/^Understanding check\s*/i, ""), 120));
    }
  }

  const topicMap = new Map<string, {
    label: string;
    snippet: string;
    questionTurnId: string | null;
    questionTurnIds: string[];
    createdAt: string;
    explanationCount: number;
    turnKeys: Set<string>;
  }>();
  for (const message of explanations.slice(0, 40)) {
    const content = cleanText(message.content);
    const snippet = firstSentences(content);
    const questionTurnId = typeof message.questionTurnId === "string" ? message.questionTurnId : null;
    const label = compact(snippet.split(/[.!?]/, 1)[0] || content, 100);
    const turnKey = questionTurnId ?? String(message.id ?? message.createdAt ?? label);
    const key = label.toLocaleLowerCase();
    const existing = topicMap.get(key);
    if (existing) {
      existing.turnKeys.add(turnKey);
      existing.explanationCount = existing.turnKeys.size;
      if (questionTurnId && !existing.questionTurnIds.includes(questionTurnId)) existing.questionTurnIds.push(questionTurnId);
    }
    else topicMap.set(key, {
      label,
      snippet,
      questionTurnId,
      questionTurnIds: questionTurnId ? [questionTurnId] : [],
      createdAt: message.createdAt instanceof Date ? message.createdAt.toISOString() : String(message.createdAt ?? ""),
      explanationCount: 1,
      turnKeys: new Set([turnKey]),
    });
  }
  const topicsCovered = [...topicMap.values()].slice(0, 15).map(({ turnKeys: _turnKeys, ...topic }) => topic);

  const sourceMap = new Map<string, Anchor & { explanationCount: number; _turns: Set<string> }>();
  for (const message of explanations) {
    const metadata = asObject(message.metadata);
    const turnKey = String(message.questionTurnId ?? message.id ?? "");
    for (const anchor of anchorsFor(metadata)) {
      const key = anchorKey(anchor);
      const existing = sourceMap.get(key);
      if (existing) existing._turns.add(turnKey);
      else sourceMap.set(key, { ...anchor, explanationCount: 1, _turns: new Set([turnKey]) });
    }
  }
  const sources = [...sourceMap.values()].map(({ _turns, ...source }) => ({
    ...source,
    explanationCount: _turns.size,
    questionTurnIds: [..._turns],
    anchor_id: source.anchor_id ?? `${source.document_id ?? source.filename}:${source.page}`,
  }));

  const spots = new Map<string, { label: string; pages: Set<string>; missedChecks: number; quizAttemptIds: Set<string>; correct: number; total: number }>();
  const getSpot = (labelValue: string) => {
    const label = compact(labelValue || "Course concept", 120);
    const key = label.toLocaleLowerCase();
    let spot = spots.get(key);
    if (!spot) {
      spot = { label, pages: new Set(), missedChecks: 0, quizAttemptIds: new Set(), correct: 0, total: 0 };
      spots.set(key, spot);
    }
    return spot;
  };
  for (const attempt of input.quizAttempts) {
    const questions = asArray(attempt.questions);
    const answers = new Map(parseAnswers(attempt.answers).map((answer) => [answer.questionIndex, answer.selectedOption]));
    questions.forEach((value, index) => {
      const question = asObject(value);
      const label = cleanText(question.topic) || cleanText(question.question) || `Quiz question ${index + 1}`;
      const spot = getSpot(label);
      const selected = answers.get(index) ?? null;
      const correct = cleanText(question.correct_option);
      spot.total += 1;
      if (selected && selected === correct) spot.correct += 1;
      else spot.missedChecks += 1;
      spot.quizAttemptIds.add(String(attempt.attemptId ?? attempt.questionTurnId ?? "quiz"));
      const turnId = typeof attempt.questionTurnId === "string" ? attempt.questionTurnId : "";
      const turnAnchors = [...sourceMap.values()].filter((source) => source._turns.has(turnId));
      turnAnchors.forEach((source) => spot.pages.add(`${source.filename} p. ${source.page}${source.section ? ` · ${source.section}` : ""}`));
    });
  }

  for (const message of input.messages) {
    if (message.messageType !== MessageType.UNDERSTANDING_CHECK) continue;
    const metadata = asObject(message.metadata);
    if (!new Set(["evaluation", "peer_evaluation"]).has(String(metadata.stage))) continue;
    const status = cleanText(metadata.understandingStatus ?? metadata.status).toLowerCase();
    const attemptCount = typeof metadata.attemptCount === "number" ? metadata.attemptCount : 0;
    if (status === "understood" && attemptCount <= 1) continue;
    const turnId = typeof message.questionTurnId === "string" ? message.questionTurnId : "";
    const label = turnLabels.get(turnId) || (turnId ? `Check on ${turnId.slice(0, 8)}` : "Understanding check");
    const spot = getSpot(label);
    spot.missedChecks += 1;
    const turnAnchors = [...sourceMap.values()].filter((source) => source._turns.has(turnId));
    turnAnchors.forEach((source) => spot.pages.add(`${source.filename} p. ${source.page}${source.section ? ` · ${source.section}` : ""}`));
  }
  const groupWeakSpots: WeakSpot[] = [...spots.values()]
    .map((spot) => ({
      label: spot.label,
      pages: [...spot.pages],
      missedChecks: spot.missedChecks,
      quizAttempts: spot.quizAttemptIds.size,
      averageQuizScore: spot.total ? Math.round(spot.correct / spot.total * 100) : null,
    }))
    .filter((spot) => spot.missedChecks > 0)
    .sort((a, b) => b.missedChecks - a.missedChecks || (a.averageQuizScore ?? 101) - (b.averageQuizScore ?? 101))
    .slice(0, 8);

  const activeDocuments = input.documents.map((document) => ({
    id: String(document.id),
    filename: String(document.filename ?? "Untitled document"),
    coveredPages: sources.filter((source) => source.document_id === document.id || source.filename === document.filename).length,
  }));
  const completedQuizAttempts = input.quizAttempts.length;
  const suggestedNext: Array<{ label: string; reason: string; questionTurnId?: string }> = [];
  if (groupWeakSpots[0]) suggestedNext.push({ label: `Review ${groupWeakSpots[0].label}`, reason: "group_weak_spot" });
  const openCheck = input.openChecks[0];
  if (openCheck?.prompt || openCheck?.topic) {
    suggestedNext.push({
      label: `Continue your check: ${compact(openCheck.prompt || openCheck.topic || "Open check", 100)}`,
      reason: "your_open_check",
      ...(openCheck.question_turn_id ? { questionTurnId: openCheck.question_turn_id } : {}),
    });
  }
  if (suggestedNext.length < 2) {
    const unexplored = activeDocuments.find((document) => document.coveredPages === 0);
    if (unexplored) suggestedNext.push({ label: `Explore ${unexplored.filename}`, reason: "unexplored_document" });
    else if (topicsCovered[0]) suggestedNext.push({ label: `Practice ${topicsCovered[0].label}`, reason: "practice_latest_topic", ...(topicsCovered[0].questionTurnId ? { questionTurnId: topicsCovered[0].questionTurnId } : {}) });
  }

  return {
    coveredTopics: topicsCovered,
    sources,
    documents: activeDocuments,
    openChecks: input.openChecks,
    groupWeakSpots,
    activity: {
      completedExplanations: new Set(explanations.map((message) => String(message.questionTurnId ?? message.id ?? ""))).size,
      completedQuizAttempts,
      activeDocuments: activeDocuments.length,
    },
    suggestedNext: suggestedNext.slice(0, 2),
    roomNotes: input.roomNotes ?? "",
  };
}

export async function getParticipantOpenChecks(
  roomId: string,
  participantId: string,
  fetcher: typeof fetch = fetch,
): Promise<OpenCheck[]> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4500);
  try {
    const response = await fetcher(
      `${config.AI_SERVICE_URL}/pending-checks/${encodeURIComponent(roomId)}/${encodeURIComponent(participantId)}`,
      { headers: { "x-service-key": config.AI_SERVICE_API_KEY }, signal: controller.signal },
    );
    if (!response.ok) return [];
    const body = await response.json() as { checks?: OpenCheck[] };
    return Array.isArray(body.checks) ? body.checks.slice(0, 5) : [];
  } catch (error) {
    console.warn("Could not load participant pending checks for recap:", error);
    return [];
  } finally {
    clearTimeout(timeout);
  }
}

export async function getRoomRecap(roomId: string, participantId: string) {
  const [room, messages, documents, quizAttempts, openChecks] = await Promise.all([
    prisma.room.findUnique({ where: { id: roomId }, select: { notes: true } }),
    prisma.message.findMany({
      where: {
        roomId,
        role: "ASSISTANT",
        messageType: { in: [MessageType.RAG, MessageType.SUPPLEMENTARY_EXPLANATION, MessageType.UNDERSTANDING_CHECK] },
      },
      orderBy: [{ createdAt: "desc" }, { id: "desc" }],
    }),
    prisma.document.findMany({ where: { roomId }, select: { id: true, filename: true }, orderBy: { createdAt: "desc" } }),
    prisma.quizAttempt.findMany({
      where: { roomId, status: QuizAttemptStatus.COMPLETED },
      select: { attemptId: true, questionTurnId: true, questions: true, answers: true },
    }),
    getParticipantOpenChecks(roomId, participantId),
  ]);
  const recap = buildRecapData({
    messages: messages as unknown as Array<Record<string, unknown>>,
    documents: documents as unknown as Array<Record<string, unknown>>,
    quizAttempts: quizAttempts as unknown as Array<Record<string, unknown>>,
    openChecks,
    roomNotes: room?.notes ?? "",
  });
  return recap;
}

export function deterministicCatchUp(recap: Awaited<ReturnType<typeof getRoomRecap>>) {
  const topics = recap.coveredTopics.slice(0, 5).map((topic) => topic.label);
  const sourceList = recap.sources.slice(0, 6).map((source) => `${source.filename}, p. ${source.page}${source.section ? ` (${source.section})` : ""}`);
  const activity = `${recap.activity.completedExplanations} explanations, ${recap.activity.completedQuizAttempts} completed quizzes, and ${recap.activity.activeDocuments} active documents`;
  const parts = [
    topics.length ? `Recent topics: ${topics.join("; ")}.` : "No completed explanations have been recorded in this room yet.",
    sourceList.length ? `Sources covered: ${sourceList.join("; ")}.` : "No source pages have been recorded yet.",
    `Room activity: ${activity}.`,
    recap.suggestedNext.length ? `Next: ${recap.suggestedNext.map((step) => step.label).join("; ")}.` : "Continue with a course question when ready.",
  ];
  return parts.join(" ");
}

export async function summarizeCatchUp(
  recap: Awaited<ReturnType<typeof getRoomRecap>>,
  summarize: (payload: Record<string, unknown>) => Promise<string>,
  usageContext?: { roomId: string; participantId: string; turnId?: string },
) {
  const payload = {
    ...(usageContext ? {
      room_id: usageContext.roomId,
      participant_id: usageContext.participantId,
      turn_id: usageContext.turnId,
    } : {}),
    topics_covered: recap.coveredTopics.slice(0, 15).map((topic) => `${topic.label}: ${topic.snippet}`),
    sources: recap.sources.slice(0, 40).map(({ filename, page, section, anchor_id, explanationCount }) => ({ filename, page, section, anchor_id, explanationCount })),
    suggested_next: recap.suggestedNext.map((step) => step.label).slice(0, 2),
    room_notes: compact(recap.roomNotes, 1200) || null,
  };
  try {
    const summary = await summarize(payload);
    return { summary, coveredTopics: recap.coveredTopics, sources: recap.sources, suggestedNext: recap.suggestedNext, mode: "llm" as const, fallbackReason: null };
  } catch (error) {
    const fallbackReason = error instanceof Error && error.message === "rate_limited" ? "rate_limited" as const : "unavailable" as const;
    return { summary: deterministicCatchUp(recap), coveredTopics: recap.coveredTopics, sources: recap.sources, suggestedNext: recap.suggestedNext, mode: "deterministic" as const, fallbackReason };
  }
}

export async function requestAiRecapSummary(payload: Record<string, unknown>): Promise<string> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 14_000);
  try {
    const response = await fetch(`${config.AI_SERVICE_URL}/recap/summarize`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-service-key": config.AI_SERVICE_API_KEY },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (response.status === 429) throw new Error("rate_limited");
    if (!response.ok) throw new Error("unavailable");
    const body = await response.json() as { summary?: unknown };
    if (typeof body.summary !== "string" || !body.summary.trim()) throw new Error("unavailable");
    return body.summary.trim();
  } catch (error) {
    if (error instanceof Error && error.message === "rate_limited") throw error;
    throw new Error("unavailable");
  } finally {
    clearTimeout(timeout);
  }
}
