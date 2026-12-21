import { ChangeEvent, FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { io, type Socket } from "socket.io-client";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bell, BookOpen, Bot, Check, ChevronDown, CircleHelp, Coins, Copy, FileText, GraduationCap,
  Info, LoaderCircle, LogOut, Menu, MessageCircle, Plus, Send, Settings2, Sparkles,
  Trash2, UserPlus, Users, X,
} from "lucide-react";
import { API_URL, ApiError, api, apiRequest, catchMeUp, getRoomRecap, getToken, setUnauthorizedHandler, uploadRoomDocument } from "./api";
import type { CatchUpRecap, DocumentIndexReadiness, DocumentUploadResult, Message, MessageType, PageAnchor, Room, RoomRecap, User } from "./types";
import { canChooseDocumentQuizDifficulty, quizReadinessFromConflict } from "./quiz-readiness";
import ConfirmationModal from "./ConfirmationModal";
import QuizInterface from "./QuizInterface";
import AdminUsageDashboard from "./AdminUsageDashboard";
import type {
  QuizAttempt,
  QuizOffer,
  QuizOption,
  QuizReviewItem,
  RoomUsage,
} from "./types";

type Membership = { room: Room; role: "ADMIN" | "STUDENT" };
type RoomDocument = { id: string; filename: string; mimeType: string; createdAt: string; status: DocumentIndexReadiness["status"]; chunkCount: number };
type RoomInvite = {
  id: string;
  roomId: string;
  status: "PENDING";
  createdAt: string;
  room: Room;
  invitedBy: User;
};
type AuthResponse = { token: string; user: User };
type PresenceUser = User;
type AiStream = { requestId: string; userId: string; question: string; answer: string; messageType: MessageType; sources: PageAnchor[] };
type SupplementaryExplanation = { requestId: string; userId: string; text: string; triggerReason: string | null; crossQuestion: string | null };
type UnderstandingStatus = "understood" | "partial_or_misconception" | "unsure";
const understandingStatusLabel: Record<UnderstandingStatus, string> = {
  understood: "Understood",
  partial_or_misconception: "Partially understood",
  unsure: "Let's review",
};
type UnderstandingEvent = {
  requestId?: string;
  roomId?: string;
  userId?: string;
  action?: "answer" | "reveal_answer" | "clarification" | "skipped" | "in_progress" | "persistence_error";
  status?: string;
  cross_question?: string | null;
  pending_check_error?: string;
  understanding_status?: UnderstandingStatus;
  understanding_feedback?: string;
  quiz_offer?: QuizOffer;
  quiz_offer_error?: string;
  follow_up_nudge?: string | null;
  attempt_count?: number;
  attempts_remaining?: number;
  loop_closed?: boolean;
};
type UnderstandingFeedback = {
  requestId: string;
  roomId: string;
  userId: string;
  crossQuestion: string;
  status: UnderstandingStatus;
  feedback: string;
  followUpNudge: string | null;
  attemptCount: number;
  attemptsRemaining: number;
  loopClosed: boolean;
};

function readPageAnchors(metadata: Message["metadata"]): PageAnchor[] {
  const raw = metadata?.anchors ?? metadata?.sources;
  if (!Array.isArray(raw)) return [];
  return raw.filter((item): item is PageAnchor => (
    typeof item === "object"
    && item !== null
    && typeof (item as PageAnchor).filename === "string"
    && typeof (item as PageAnchor).page === "number"
  ));
}

function PageAnchorBadges({
  anchors,
  sourceStatus,
}: {
  anchors: PageAnchor[];
  sourceStatus: unknown;
}) {
  if (!anchors.length) {
    return sourceStatus === "supplementary_only"
      ? <div className="page-anchor-list"><span className="page-anchor-unbacked">Outside uploaded PDF · supplementary explanation</span></div>
      : null;
  }
  return (
    <div className="page-anchor-list" aria-label="Page / Section Anchors">
      {anchors.map((anchor) => (
        <span className="page-anchor-badge" key={anchor.anchor_id ?? `${anchor.document_id ?? anchor.filename}:${anchor.page}`} title={anchor.snippet ?? "Retrieved course passage"}>
          <FileText size={12} />
          <span><small>PAGE / SECTION ANCHOR</small><strong>{anchor.filename} · p. {anchor.page}{anchor.section ? ` · ${anchor.section}` : ""}</strong></span>
        </span>
      ))}
    </div>
  );
}
type PrivateClarification = {
  requestId: string;
  roomId: string;
  userId: string;
  text: string;
  crossQuestion: string | null;
  attemptsRemaining: number;
};
type ConfirmationAction = { title: string; message: string; confirmLabel: string; run: () => Promise<void> };

const toUnderstandingFeedback = (
  event: UnderstandingEvent,
  roomId: string,
  userId: string,
): UnderstandingFeedback | null => {
  if (
    !event.requestId
    || !event.cross_question
    || !event.understanding_status
    || !event.understanding_feedback
  ) return null;
  return {
    requestId: event.requestId,
    roomId: event.roomId ?? roomId,
    userId: event.userId ?? userId,
    crossQuestion: event.cross_question,
    status: event.understanding_status,
    feedback: event.understanding_feedback,
    followUpNudge: event.follow_up_nudge ?? null,
    attemptCount: event.attempt_count ?? 1,
    attemptsRemaining: event.attempts_remaining ?? 0,
    loopClosed: event.loop_closed ?? event.understanding_status === "understood",
  };
};

const displayTime = (value: string) => new Date(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const messageTypeLabel = (messageType: MessageType) => ({
  CHAT: "Chat",
  PROMPT: "Prompt",
  RAG: "RAG Query",
  QUIZ: "Quiz",
  SUPPLEMENTARY_EXPLANATION: "Supplementary context",
  UNDERSTANDING_CHECK: "Understanding check",
  QUIZ_REVIEW: "Your quiz review",
})[messageType];
const appendMessage = (current: Message[], incoming: Message[]) => {
  const byId = new Map(current.map((item) => [item.id, item]));
  for (const item of incoming) byId.set(item.id, item);
  return [...byId.values()].sort((a, b) => a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id));
};

export default function App() {
  const [token, setToken] = useState(getToken());
  const [user, setUser] = useState<User | null>(() => {
    if (!getToken()) {
      localStorage.removeItem("study-user");
      return null;
    }
    const saved = localStorage.getItem("study-user");
    if (!saved) return null;
    try {
      return JSON.parse(saved) as User;
    } catch {
      localStorage.removeItem("study-user");
      return null;
    }
  });
  const [memberships, setMemberships] = useState<Membership[]>([]);
  const [invites, setInvites] = useState<RoomInvite[]>([]);
  const [activeRoom, setActiveRoom] = useState<Room | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [documents, setDocuments] = useState<RoomDocument[]>([]);
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | null>(null);
  const [documentUrl, setDocumentUrl] = useState<string | null>(null);
  const [notes, setNotes] = useState("");
  const [showNotes, setShowNotes] = useState(false);
  const [members, setMembers] = useState<PresenceUser[]>([]);
  const [socket, setSocket] = useState<Socket | null>(null);
  const [message, setMessage] = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<PageAnchor[]>([]);
  const [beyondPdfExplanation, setBeyondPdfExplanation] = useState("");
  const [supplementaryExplanations, setSupplementaryExplanations] = useState<SupplementaryExplanation[]>([]);
  const [understandingFeedback, setUnderstandingFeedback] = useState<UnderstandingFeedback[]>([]);
  const [quizOffer, setQuizOffer] = useState<QuizOffer | null>(null);
  const [activeQuiz, setActiveQuiz] = useState<QuizAttempt | null>(null);
  const [quizBusy, setQuizBusy] = useState(false);
  const [quizError, setQuizError] = useState("");
  const [quizIndexTimedOut, setQuizIndexTimedOut] = useState(false);
  const [quizStatusCheckVersion, setQuizStatusCheckVersion] = useState(0);
  const [privateClarifications, setPrivateClarifications] = useState<PrivateClarification[]>([]);
  const [forceBeyondPdf, setForceBeyondPdf] = useState(false);
  const [typing, setTyping] = useState<string | null>(null);
  const [authError, setAuthError] = useState("");
  const [notice, setNotice] = useState("");
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [busy, setBusy] = useState(false);
  const [roomsLoading, setRoomsLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [documentsLoading, setDocumentsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState("");
  const [duplicateFileOverride, setDuplicateFileOverride] = useState<File | null>(null);
  const [sending, setSending] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [hasStreamingToken, setHasStreamingToken] = useState(false);
  const [aiStreams, setAiStreams] = useState<Record<string, AiStream>>({});
  const [confirmation, setConfirmation] = useState<ConfirmationAction | null>(null);
  const [confirmationBusy, setConfirmationBusy] = useState(false);
  const [showMembers, setShowMembers] = useState(false);
  const [showRoomDetails, setShowRoomDetails] = useState(false);
  const [showRecap, setShowRecap] = useState(false);
  const [roomRecap, setRoomRecap] = useState<RoomRecap | null>(null);
  const [catchUpResult, setCatchUpResult] = useState<CatchUpRecap | null>(null);
  const [recapLoading, setRecapLoading] = useState(false);
  const [catchUpLoading, setCatchUpLoading] = useState(false);
  const [recapError, setRecapError] = useState("");
  const [highlightedCheckTurn, setHighlightedCheckTurn] = useState<string | null>(null);
  const [roomLinkCopied, setRoomLinkCopied] = useState(false);
  const [roomIdInput, setRoomIdInput] = useState("");
  const [joiningRoom, setJoiningRoom] = useState(false);
  const [showInvites, setShowInvites] = useState(false);
  const [showInviteModal, setShowInviteModal] = useState(false);
  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteLookup, setInviteLookup] = useState<"idle" | "invalid" | "searching" | "found" | "not-found" | "error">("idle");
  const [inviteCandidate, setInviteCandidate] = useState<User | null>(null);
  const [inviteFeedback, setInviteFeedback] = useState("");
  const [inviteSent, setInviteSent] = useState(false);
  const [inviteBusy, setInviteBusy] = useState(false);
  const [acceptingInviteId, setAcceptingInviteId] = useState<string | null>(null);
  const [showCopilot, setShowCopilot] = useState(true);
  const [menuOpen, setMenuOpen] = useState(false);
  const [dark, setDark] = useState(true);
  const [isAdmin, setIsAdmin] = useState<boolean | null>(null);
  const [adminDashboardOpen, setAdminDashboardOpen] = useState(window.location.pathname === "/admin/usage");
  const [showRoomUsage, setShowRoomUsage] = useState(false);
  const [roomUsage, setRoomUsage] = useState<RoomUsage | null>(null);
  const [roomUsageLoading, setRoomUsageLoading] = useState(false);
  const [roomUsageError, setRoomUsageError] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const uploadRef = useRef<HTMLInputElement>(null);
  const notesTimer = useRef<number | undefined>(undefined);
  const activeRoomRef = useRef<Room | null>(activeRoom);
  const activeAiRequestRef = useRef<string | null>(null);
  const socketRef = useRef<Socket | null>(null);
  const roomMembership = useMemo(() => memberships.find(({ room }) => room.id === activeRoom?.id), [memberships, activeRoom]);
  const visibleQuizOffer = quizOffer?.roomId === activeRoom?.id ? quizOffer : null;
  const offeredDocument = visibleQuizOffer?.documentId
    ? documents.find((document) => document.id === visibleQuizOffer.documentId)
    : undefined;
  const quizDocumentStatus = offeredDocument?.status ?? "indexing";
  const quizDocumentChunkCount = offeredDocument?.chunkCount ?? 0;
  const quizDifficultyReady = canChooseDocumentQuizDifficulty(quizDocumentStatus, quizDocumentChunkCount);

  useEffect(() => {
    const roomId = visibleQuizOffer?.roomId;
    const documentId = visibleQuizOffer?.documentId;
    if (!roomId || !documentId || visibleQuizOffer?.mode === "followup" || visibleQuizOffer?.attemptId || quizDocumentStatus !== "indexing") return;
    let active = true;
    let timer: number | undefined;
    const startedAt = Date.now();
    const poll = async () => {
      if (!active) return;
      if (Date.now() - startedAt >= 60_000) {
        setQuizIndexTimedOut(true);
        return;
      }
      try {
        const readiness = await api<DocumentIndexReadiness>(
          `/api/rooms/${encodeURIComponent(roomId)}/documents/${encodeURIComponent(documentId)}/status`,
        );
        if (!active) return;
        setDocuments((current) => current.map((document) => document.id === documentId
          ? { ...document, status: readiness.status, chunkCount: readiness.chunkCount }
          : document));
        if (readiness.status !== "indexing") {
          setQuizIndexTimedOut(false);
          return;
        }
      } catch {
        // Transient status-service errors keep the card in its safe, locked state.
      }
      if (active) timer = window.setTimeout(poll, 2500);
    };
    timer = window.setTimeout(poll, 0);
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [visibleQuizOffer?.roomId, visibleQuizOffer?.documentId, visibleQuizOffer?.mode, visibleQuizOffer?.attemptId, quizDocumentStatus, quizStatusCheckVersion]);

  function clearSession(message = "") {
    socketRef.current?.disconnect();
    socketRef.current = null;
    if (notesTimer.current) window.clearTimeout(notesTimer.current);
    notesTimer.current = undefined;
    activeRoomRef.current = null;
    localStorage.removeItem("study-token");
    localStorage.removeItem("study-user");
    setToken(null);
    setUser(null);
    setSocket(null);
    setMemberships([]);
    setInvites([]);
    setActiveRoom(null);
    setMessages([]);
    setDocuments([]);
    setSelectedDocumentId(null);
    setDocumentUrl(null);
    setNotes("");
    setMembers([]);
    setTyping(null);
    setMessage("");
    setQuestion("");
    setAnswer("");
    setSources([]);
    setBeyondPdfExplanation("");
    setSupplementaryExplanations([]);
    setUnderstandingFeedback([]);
    setQuizOffer(null);
    setActiveQuiz(null);
    setPrivateClarifications([]);
    setAiStreams({});
    setIsStreaming(false);
    setHasStreamingToken(false);
    setForceBeyondPdf(false);
    setIsAdmin(null);
    setAdminDashboardOpen(false);
    setShowRoomUsage(false);
    setRoomUsage(null);
    setQuizBusy(false);
    setSending(false);
    setRoomsLoading(false);
    setHistoryLoading(false);
    setDocumentsLoading(false);
    setUploading(false);
    setShowNotes(false);
    setShowMembers(false);
    setShowRoomDetails(false);
    setShowInvites(false);
    setShowInviteModal(false);
    setMenuOpen(false);
    setInviteEmail("");
    setInviteCandidate(null);
    setInviteFeedback("");
    setInviteSent(false);
    setInviteBusy(false);
    setInviteLookup("idle");
    setAcceptingInviteId(null);
    setJoiningRoom(false);
    setConfirmation(null);
    setConfirmationBusy(false);
    setRoomIdInput("");
    setNotice("");
    setAuthError(message);
    setAuthMode("login");
    activeAiRequestRef.current = null;
    window.history.replaceState(null, "", "/");
  }

  useEffect(() => setUnauthorizedHandler((message) => {
    const userMessage = message.toLowerCase().includes("expired")
      ? "Your session has expired. Please sign in again."
      : "Your session is no longer valid. Please sign in again.";
    clearSession(userMessage);
  }), []);

  useEffect(() => {
    activeRoomRef.current = activeRoom;
    if (activeRoom && !adminDashboardOpen) {
      window.history.replaceState(null, "", `/rooms/${encodeURIComponent(activeRoom.id)}`);
    }
  }, [activeRoom, adminDashboardOpen]);

  useEffect(() => {
    if (!token) {
      setIsAdmin(null);
      return;
    }
    let cancelled = false;
    setIsAdmin(null);
    api<{ isAdmin: boolean }>("/api/admin/usage/access")
      .then((access) => { if (!cancelled) setIsAdmin(access.isAdmin); })
      .catch(() => { if (!cancelled) setIsAdmin(false); });
    return () => { cancelled = true; };
  }, [token]);

  useEffect(() => {
    const closeCopilotOnSmallScreens = () => {
      if (window.innerWidth <= 680) setShowCopilot(false);
    };
    closeCopilotOnSmallScreens();
    window.addEventListener("resize", closeCopilotOnSmallScreens);
    return () => window.removeEventListener("resize", closeCopilotOnSmallScreens);
  }, []);

  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    setRoomsLoading(true);
    (async () => {
      try {
        const rooms = await api<Membership[]>("/api/rooms");
        if (cancelled) return;
        setMemberships(rooms);
        const roomPath = window.location.pathname.match(/^\/rooms\/([^/]+)\/?$/);
        const requestedRoomId = roomPath ? decodeURIComponent(roomPath[1]) : "";
        if (requestedRoomId) {
          try {
            const room = await api<Room>("/api/rooms/join", {
              method: "POST",
              body: JSON.stringify({ roomId: requestedRoomId }),
            });
            if (cancelled) return;
            const membership = rooms.find((item) => item.room.id === room.id);
            setMemberships(membership
              ? rooms
              : [{ room, role: "STUDENT" }, ...rooms]);
            setActiveRoom(room);
            window.history.replaceState(null, "", `/rooms/${encodeURIComponent(room.id)}`);
            return;
          } catch (error) {
            if (!cancelled) setNotice(error instanceof Error ? error.message : "Could not join the shared room");
          }
        }
        if (rooms[0]) setActiveRoom(rooms[0].room);
      } catch (error) {
        if (!cancelled) setNotice(error instanceof Error ? error.message : "Could not load study rooms");
      } finally {
        if (!cancelled) setRoomsLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [token]);

  useEffect(() => {
    if (!token) {
      setInvites([]);
      return;
    }
    let cancelled = false;
    api<RoomInvite[]>("/api/invites")
      .then((loaded) => { if (!cancelled) setInvites(loaded); })
      .catch((error: Error) => { if (!cancelled) setNotice(error.message); });
    return () => { cancelled = true; };
  }, [token]);

  useEffect(() => {
    if (!showInviteModal || !inviteEmail.trim()) {
      setInviteCandidate(null);
      setInviteLookup("idle");
      return;
    }
    const email = inviteEmail.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      setInviteCandidate(null);
      setInviteLookup("invalid");
      return;
    }
    if (email.toLowerCase() === user?.email?.toLowerCase()) {
      setInviteCandidate(null);
      setInviteLookup("error");
      setInviteFeedback("You are already a member of this room.");
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      setInviteLookup("searching");
      setInviteCandidate(null);
      api<{ user: User | null }>(`/api/users/search?email=${encodeURIComponent(email)}`)
        .then(({ user: found }) => {
          if (cancelled) return;
          setInviteCandidate(found);
          setInviteLookup(found ? "found" : "not-found");
        })
        .catch((error: Error) => {
          if (cancelled) return;
          setInviteLookup("error");
          setInviteFeedback(error.message);
        });
    }, 300);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [inviteEmail, showInviteModal, user?.email]);

  useEffect(() => {
    if (!token) return;
    const connection = io(import.meta.env.VITE_SOCKET_URL ?? API_URL, {
      auth: { token },
      reconnection: true,
      reconnectionAttempts: 8,
      reconnectionDelay: 600,
    });
    socketRef.current = connection;
    setSocket(connection);
    connection.on("connect_error", (error: Error & { data?: { code?: string } }) => {
      const code = error.data?.code;
      if (code === "AUTHENTICATION_REQUIRED" || code === "INVALID_TOKEN" || code === "SESSION_EXPIRED") {
        if (getToken() !== token) return;
        const userMessage = code === "SESSION_EXPIRED"
          ? "Your session has expired. Please sign in again."
          : "Your session is no longer valid. Please sign in again.";
        clearSession(userMessage);
      } else {
        setNotice(error.message);
      }
    });
    connection.on("connect", () => {
      api<RoomInvite[]>("/api/invites")
        .then((loaded) => setInvites(loaded))
        .catch((error: Error) => setNotice(error.message));
      const room = activeRoomRef.current;
      if (room) {
        connection.emit("join-room", { roomId: room.id });
        api<Message[]>(`/api/rooms/${room.id}/messages`)
          .then((loaded) => setMessages((current) => appendMessage(current, loaded)))
          .catch((error: Error) => setNotice(error.message));
        api<RoomDocument[]>(`/api/rooms/${room.id}/documents`)
          .then((loaded) => {
            setDocuments(loaded);
            setSelectedDocumentId((current) => loaded.some((document) => document.id === current) ? current : loaded[0]?.id ?? null);
          })
          .catch((error: Error) => setNotice(error.message));
      }
    });
    connection.on("new-message", (incoming: Message) => {
      if (incoming.roomId === activeRoomRef.current?.id) setMessages((current) => appendMessage(current, [incoming]));
    });
    connection.on("message-removed", ({ roomId, messageId }: { roomId: string; messageId: string }) => {
      if (roomId === activeRoomRef.current?.id) {
        setMessages((current) => current.filter((message) => message.id !== messageId));
      }
    });
    connection.on("invite-received", (incoming: RoomInvite) => {
      setInvites((current) => [incoming, ...current.filter((invite) => invite.id !== incoming.id)]);
    });
    connection.on("room-users", (online: PresenceUser[]) => setMembers(online));
    connection.on("typing", ({ name }: { name: string }) => {
      setTyping(name);
      window.setTimeout(() => setTyping(null), 1800);
    });
    connection.on("ai-token", ({ text, requestId }: { text: string; requestId: string }) => {
      setAiStreams((current) => {
        const stream = current[requestId];
        return stream ? { ...current, [requestId]: { ...stream, answer: stream.answer + text } } : current;
      });
      if (activeAiRequestRef.current === requestId) {
        setHasStreamingToken(true);
        setAnswer((current) => current + text);
      }
    });
    connection.on("ai-event", (event: {
      type?: string;
      requestId?: string;
      question?: string;
      userId?: string;
      messageType?: MessageType;
      message_type?: MessageType;
      text?: string;
      sources?: PageAnchor[];
      beyond_pdf_explanation?: string | null;
      explanation_triggered?: boolean;
      trigger_reason?: string | null;
      explanation_error?: string;
      pending_check_error?: string;
      cross_question?: string | null;
    }) => {
      if (event.type === "start" && event.requestId) {
        const stream: AiStream = { requestId: event.requestId, userId: event.userId ?? "", question: event.question ?? "", answer: "", messageType: event.message_type ?? event.messageType ?? "RAG", sources: [] };
        setAiStreams((current) => ({ ...current, [stream.requestId]: stream }));
        activeAiRequestRef.current = stream.requestId;
        setAnswer("");
        setSources([]);
        setBeyondPdfExplanation("");
        setIsStreaming(true);
        setHasStreamingToken(false);
      }
      if (event.type === "sources" && event.sources && event.requestId) {
        setAiStreams((current) => {
          const stream = current[event.requestId!];
          return stream ? { ...current, [event.requestId!]: { ...stream, sources: event.sources! } } : current;
        });
        if (activeAiRequestRef.current === event.requestId) setSources(event.sources);
      }
      if (
        event.type === "explanation"
        && event.requestId
        && typeof event.beyond_pdf_explanation === "string"
        && event.beyond_pdf_explanation.trim()
      ) {
        const explanation = {
          requestId: event.requestId,
          userId: event.userId ?? "",
          text: event.beyond_pdf_explanation,
          triggerReason: event.trigger_reason ?? null,
          crossQuestion: event.cross_question ?? null,
        };
        setSupplementaryExplanations((current) => [
          ...current.filter((item) => item.requestId !== explanation.requestId),
          explanation,
        ].slice(-30));
        if (
          activeAiRequestRef.current === event.requestId
          || event.userId === user?.id
        ) {
          setBeyondPdfExplanation(explanation.text);
        }
        if (event.pending_check_error) setNotice(event.pending_check_error);
      }
      if (event.type === "explanation" && event.explanation_error) {
        setNotice(event.explanation_error);
      }
      if ((event.type === "complete" || event.type === "error") && event.requestId) {
        setAiStreams((current) => {
          const remaining = { ...current };
          delete remaining[event.requestId!];
          return remaining;
        });
        if (activeAiRequestRef.current === event.requestId) {
          activeAiRequestRef.current = null;
          setIsStreaming(false);
          if (event.type === "error") setNotice(event.text ?? "The AI copilot could not complete that answer.");
        }
      }
    });
    connection.on("understanding-feedback", (event: UnderstandingEvent) => {
      const feedback = toUnderstandingFeedback(
        event,
        activeRoomRef.current?.id ?? "",
        user?.id ?? "",
      );
      if (!feedback || feedback.userId !== user?.id) return;
      setUnderstandingFeedback((current) => [
        ...current.filter((item) => item.requestId !== feedback.requestId),
        feedback,
      ].slice(-30));
      if (event.quiz_offer && event.roomId === activeRoomRef.current?.id) {
        setQuizOffer(event.quiz_offer);
      }
      if (event.quiz_offer_error) setNotice(event.quiz_offer_error);
    });
    connection.on("quiz-offer", (event: QuizOffer) => {
      if (
        event.userId !== user?.id
        || event.roomId !== activeRoomRef.current?.id
      ) return;
      setQuizOffer(event);
    });
    connection.on("cross-question-clarification", (event: UnderstandingEvent & {
      private_answer?: string;
    }) => {
      if (
        !event.requestId
        || !event.roomId
        || event.userId !== user?.id
        || !event.private_answer
      ) return;
      setPrivateClarifications((current) => [
        ...current.filter((item) => item.requestId !== event.requestId),
        {
          requestId: event.requestId!,
          roomId: event.roomId!,
          userId: event.userId!,
          text: event.private_answer!,
          crossQuestion: event.cross_question ?? null,
          attemptsRemaining: event.attempts_remaining ?? 0,
        },
      ].slice(-30));
    });
    connection.on("cross-question-state", (event: UnderstandingEvent) => {
      if (event.roomId !== activeRoomRef.current?.id || event.userId !== user?.id) return;
      if (event.action === "skipped") {
        setNotice("Understanding check skipped.");
      } else if (event.action === "in_progress") {
        setNotice("Your understanding check is already being evaluated.");
      } else if (event.action === "persistence_error") {
        setNotice(event.understanding_feedback ?? "The understanding check could not be saved.");
      }
    });
    connection.on("room-messages-cleared", () => setMessages([]));
    connection.on("document-added", (document: RoomDocument) => {
      setDocuments((current) => current.some((item) => item.id === document.id) ? current : [document, ...current]);
    });
    connection.on("document-deleted", ({ documentId }: { documentId: string }) => {
      setDocuments((current) => current.filter((document) => document.id !== documentId));
      setSelectedDocumentId((current) => current === documentId ? null : current);
    });
    connection.on("room-deleted", ({ roomId }: { roomId: string }) => {
      setMemberships((current) => current.filter((membership) => membership.room.id !== roomId));
      setActiveRoom((current) => current?.id === roomId ? null : current);
    });
    connection.on("room-membership-changed", ({ userId, action }: { userId: string; action: string }) => {
      if (userId === user?.id && action === "left") {
        setMemberships((current) => current.filter((membership) => membership.room.id !== activeRoomRef.current?.id));
      }
    });
    connection.on("room-notes", ({ notes: sharedNotes }: { notes: string }) => setNotes(sharedNotes));
    return () => {
      connection.disconnect();
      if (socketRef.current === connection) socketRef.current = null;
      setSocket(null);
    };
  }, [token, user?.id]);

  useEffect(() => {
    if (!socket || !activeRoom) return;
    setMessages([]);
    setMembers([]);
    setDocuments([]);
    setQuizOffer(null);
    setActiveQuiz(null);
    setAiStreams({});
    setAnswer("");
    setSources([]);
    setBeyondPdfExplanation("");
    setSupplementaryExplanations([]);
    setPrivateClarifications([]);
    setIsStreaming(false);
    activeAiRequestRef.current = null;
    setSelectedDocumentId(null);
    setHistoryLoading(true);
    setDocumentsLoading(true);
    socket.emit("join-room", { roomId: activeRoom.id }, (result: { error?: string }) => {
      if (result.error) setNotice(result.error);
    });
    let cancelled = false;
    api<Message[]>(`/api/rooms/${activeRoom.id}/messages`)
      .then((loaded) => {
        if (!cancelled) setMessages((current) => appendMessage(current, loaded));
      })
      .catch((error: Error) => { if (!cancelled) setNotice(error.message); })
      .finally(() => { if (!cancelled) setHistoryLoading(false); });
    api<RoomDocument[]>(`/api/rooms/${activeRoom.id}/documents`)
      .then((loaded) => {
        if (!cancelled) {
          setDocuments(loaded);
          setSelectedDocumentId(loaded[0]?.id ?? null);
        }
      })
      .catch((error: Error) => { if (!cancelled) setNotice(error.message); })
      .finally(() => { if (!cancelled) setDocumentsLoading(false); });
    api<{ notes: string }>(`/api/rooms/${activeRoom.id}/notes`)
      .then((response) => { if (!cancelled) setNotes(response.notes); })
      .catch((error: Error) => setNotice(error.message));
    api<QuizAttempt | null>(`/api/quizzes/pending?roomId=${encodeURIComponent(activeRoom.id)}`)
      .then((pendingQuiz) => {
        if (cancelled || !pendingQuiz) return;
        if (pendingQuiz.status === "in_progress") {
          setActiveQuiz(pendingQuiz);
        } else {
          setQuizOffer({
            attemptId: pendingQuiz.attemptId,
            quizId: pendingQuiz.quizId,
            roomId: pendingQuiz.roomId,
            userId: user?.id ?? "",
            mode: pendingQuiz.mode,
            reason: pendingQuiz.mode === "followup" ? "followup" : "requested",
            difficulty: pendingQuiz.difficulty as "followup" | "easy" | "medium" | "hard" | undefined,
            totalQuestions: pendingQuiz.totalQuestions,
          });
        }
      })
      .catch((error: Error) => { if (!cancelled) setNotice(error.message); });
    return () => {
      cancelled = true;
      socket.emit("leave-room", { roomId: activeRoom.id });
    };
  }, [socket, activeRoom]);

  useEffect(() => {
    const selected = documents.find((document) => document.id === selectedDocumentId);
    if (!activeRoom || !selected || !token) {
      setDocumentUrl(null);
      return;
    }
    let cancelled = false;
    let objectUrl: string | null = null;
    apiRequest(`/api/rooms/${activeRoom.id}/documents/${selected.id}/content`)
      .then(async (response) => {
        if (!response.ok) throw new Error("Could not load this course material");
        return response.blob();
      })
      .then((blob) => {
        objectUrl = URL.createObjectURL(blob);
        if (cancelled) URL.revokeObjectURL(objectUrl);
        else setDocumentUrl(objectUrl);
      })
      .catch((error: Error) => setNotice(error.message));
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [activeRoom, documents, selectedDocumentId, token]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, answer, aiStreams, supplementaryExplanations, typing]);

  async function authenticate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setAuthError("");
    const form = new FormData(event.currentTarget);
    try {
      const response = await api<AuthResponse>(`/api/auth/${authMode === "signup" ? "signup" : "login"}`, {
        method: "POST",
        body: JSON.stringify({
          email: form.get("email"),
          password: form.get("password"),
          ...(authMode === "signup" ? { name: form.get("name") } : {}),
        }),
      });
      localStorage.setItem("study-token", response.token);
      localStorage.setItem("study-user", JSON.stringify(response.user));
      setToken(response.token);
      setUser(response.user);
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : "Unable to sign in");
    } finally { setBusy(false); }
  }

  function signOut() {
    clearSession();
  }

  async function createRoom(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    try {
      const room = await api<Room>("/api/rooms", { method: "POST", body: JSON.stringify({ name: form.get("roomName") }) });
      setMemberships((current) => [{ room, role: "ADMIN" }, ...current]);
      setActiveRoom(room);
      setMenuOpen(false);
    } catch (error) { setNotice(error instanceof Error ? error.message : "Could not create room"); }
  }

  async function joinRoom(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const roomId = roomIdInput.trim();
    if (!roomId || joiningRoom) return;
    setJoiningRoom(true);
    try {
      const room = await api<Room>("/api/rooms/join", {
        method: "POST",
        body: JSON.stringify({ roomId }),
      });
      setMemberships((current) => current.some((item) => item.room.id === room.id) ? current : [{ room, role: "STUDENT" }, ...current]);
      setActiveRoom(room);
      window.history.pushState(null, "", `/rooms/${encodeURIComponent(room.id)}`);
      setRoomIdInput("");
      setMenuOpen(false);
      setNotice(`Joined ${room.name}.`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Could not join room");
    } finally {
      setJoiningRoom(false);
    }
  }

  async function copyRoomLink() {
    if (!activeRoom) return;
    const roomLink = `${window.location.origin}/rooms/${encodeURIComponent(activeRoom.id)}`;
    try {
      await navigator.clipboard.writeText(roomLink);
      setRoomLinkCopied(true);
      window.setTimeout(() => setRoomLinkCopied(false), 1800);
    } catch (error) {
      setNotice(error instanceof Error ? `Could not copy room link: ${error.message}` : "Could not copy room link");
    }
  }

  async function sendInvite(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!activeRoom || !inviteCandidate || inviteBusy) return;
    setInviteBusy(true);
    setInviteFeedback("");
    try {
      await api<{ invite: RoomInvite }>(`/api/rooms/${activeRoom.id}/invite`, {
        method: "POST",
        body: JSON.stringify({ email: inviteCandidate.email }),
      });
      setInviteFeedback(`User found - invite sent to ${inviteCandidate.email}!`);
      setInviteSent(true);
    } catch (error) {
      setInviteFeedback(error instanceof Error ? error.message : "The invitation could not be sent.");
    } finally {
      setInviteBusy(false);
    }
  }

  async function acceptInvite(invite: RoomInvite) {
    if (acceptingInviteId) return;
    setAcceptingInviteId(invite.id);
    try {
      const membership = await api<Membership>(`/api/invites/${invite.id}/accept`, { method: "POST" });
      setMemberships((current) => current.some((item) => item.room.id === membership.room.id)
        ? current
        : [membership, ...current]);
      setActiveRoom(membership.room);
      setInvites((current) => current.filter((item) => item.id !== invite.id));
      setShowInvites(false);
      setNotice(`You joined ${membership.room.name}.`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The invitation could not be accepted.");
    } finally {
      setAcceptingInviteId(null);
    }
  }

  async function openRecap() {
    if (!activeRoom) return;
    setShowRecap(true);
    setRecapLoading(true);
    setRecapError("");
    setCatchUpResult(null);
    try {
      setRoomRecap(await getRoomRecap(activeRoom.id));
    } catch (error) {
      setRecapError(error instanceof Error ? error.message : "Room recap could not be loaded.");
    } finally {
      setRecapLoading(false);
    }
  }

  async function toggleRoomUsage() {
    if (!activeRoom || !isAdmin) return;
    if (showRoomUsage) {
      setShowRoomUsage(false);
      return;
    }
    setShowRoomUsage(true);
    setRoomUsageLoading(true);
    setRoomUsageError("");
    try {
      setRoomUsage(await api<RoomUsage>(`/api/rooms/${encodeURIComponent(activeRoom.id)}/usage`));
    } catch (error) {
      setRoomUsageError(error instanceof Error ? error.message : "Room usage could not be loaded.");
      setRoomUsage(null);
    } finally {
      setRoomUsageLoading(false);
    }
  }

  function openUsageDashboard() {
    setShowRoomUsage(false);
    setAdminDashboardOpen(true);
    window.history.pushState(null, "", "/admin/usage");
  }

  function closeUsageDashboard() {
    setAdminDashboardOpen(false);
    window.history.replaceState(null, "", activeRoom ? `/rooms/${encodeURIComponent(activeRoom.id)}` : "/");
  }

  async function generateCatchUp() {
    if (!activeRoom || catchUpLoading) return;
    setCatchUpLoading(true);
    setRecapError("");
    try {
      setCatchUpResult(await catchMeUp(activeRoom.id));
    } catch (error) {
      setRecapError(error instanceof Error ? error.message : "Catch Me Up could not be generated.");
    } finally {
      setCatchUpLoading(false);
    }
  }

  function jumpToCheck(questionTurnId: string) {
    const matches = [...document.querySelectorAll<HTMLElement>("[data-question-turn-id]")]
      .filter((element) => element.dataset.questionTurnId === questionTurnId);
    const target = matches.find((element) => element.dataset.messageType === "UNDERSTANDING_CHECK") ?? matches[0];
    if (!target) return;
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    setHighlightedCheckTurn(questionTurnId);
    window.setTimeout(() => setHighlightedCheckTurn((current) => current === questionTurnId ? null : current), 1800);
  }

  async function uploadDocument(event: ChangeEvent<HTMLInputElement> | undefined, allowDuplicate = false, overrideFile?: File) {
    const file = overrideFile ?? event?.target.files?.[0];
    if (!file || !activeRoom) return;
    setUploading(true);
    setUploadFeedback("");
    try {
      const response = await uploadRoomDocument(activeRoom.id, file, allowDuplicate);
      const result = await response.json() as DocumentUploadResult & { error?: string; detail?: string };
      if (!response.ok) {
        if (response.status === 409) {
          setDuplicateFileOverride(file);
          setUploadFeedback(`Shares ~${Math.round((result.overlapRatio ?? 0) * 100)}% content with ${result.similarFilename ?? "an existing document"}. Upload again with duplicate override if intentional.`);
          return;
        }
        throw new Error(result.error ?? result.detail ?? "Document upload failed");
      }
      setDocuments((current) => current.some((document) => document.id === result.id) ? current : [result, ...current]);
      setSelectedDocumentId(result.id);
      if (result.duplicateStatus === "warning") {
        setUploadFeedback(`Shares ~${Math.round((result.overlapRatio ?? 0) * 100)}% content with ${result.similarFilename ?? "another room document"}.`);
      } else setNotice(`${file.name} is ready for the AI copilot.`);
      setDuplicateFileOverride(null);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Document upload failed");
    } finally {
      setUploading(false);
      if (event) event.target.value = "";
    }
  }

  function requestConfirmation(action: ConfirmationAction) {
    setConfirmation(action);
  }

  async function runConfirmation() {
    if (!confirmation || confirmationBusy) return;
    setConfirmationBusy(true);
    try {
      await confirmation.run();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The action could not be completed");
    } finally {
      setConfirmationBusy(false);
      setConfirmation(null);
    }
  }

  function confirmDeleteDocument(document: RoomDocument) {
    if (!activeRoom) return;
    const room = activeRoom;
    requestConfirmation({
      title: "Delete course material?",
      message: `“${document.filename}” and its indexed content will be removed from this room.`,
      confirmLabel: "Delete material",
      run: async () => {
        await api<void>(`/api/rooms/${room.id}/documents/${document.id}`, { method: "DELETE" });
        setDocuments((current) => current.filter((item) => item.id !== document.id));
        setSelectedDocumentId((current) => current === document.id ? null : current);
        setNotice("Course material deleted.");
      },
    });
  }

  function confirmClearHistory() {
    if (!activeRoom) return;
    const room = activeRoom;
    requestConfirmation({
      title: "Clear room chat history?",
      message: "All messages in this room will be permanently deleted for every member.",
      confirmLabel: "Clear history",
      run: async () => {
        await api<void>(`/api/rooms/${room.id}/messages`, { method: "DELETE" });
        setMessages([]);
        setNotice("Room chat history cleared.");
      },
    });
  }

  function confirmRoomExit() {
    if (!activeRoom || !roomMembership) return;
    const room = activeRoom;
    const isAdmin = roomMembership.role === "ADMIN";
    requestConfirmation({
      title: isAdmin ? "Delete this study room?" : "Leave this study room?",
      message: isAdmin
        ? "The room, its chat history, uploaded materials, and memberships will be permanently deleted."
        : "You will lose access to this room and its shared materials until you join again.",
      confirmLabel: isAdmin ? "Delete room" : "Leave room",
      run: async () => {
        await api<void>(
          isAdmin ? `/api/rooms/${room.id}` : `/api/rooms/${room.id}/membership`,
          { method: "DELETE" },
        );
        if (!isAdmin) socket?.emit("leave-room", { roomId: room.id });
        const remaining = memberships.filter((item) => item.room.id !== room.id);
        setMemberships(remaining);
        setActiveRoom(remaining[0]?.room ?? null);
        setNotice(isAdmin ? "Study room deleted." : "You left the study room.");
      },
    });
  }

  function updateNotes(value: string) {
    setNotes(value);
    if (notesTimer.current) window.clearTimeout(notesTimer.current);
    if (activeRoom && socket) {
      notesTimer.current = window.setTimeout(() => {
        socket.emit("update-notes", { roomId: activeRoom.id, notes: value }, (result: { error?: string }) => {
          if (result.error) setNotice(result.error);
        });
      }, 450);
    }
  }

  async function startOfferedQuiz(difficulty?: "easy" | "medium" | "hard", questionCount?: 1 | 2 | 3) {
    if (!quizOffer || !activeRoom || quizOffer.roomId !== activeRoom.id || quizBusy) return;
    setQuizBusy(true);
    setQuizError("");
    if (!quizOffer.attemptId && !quizDifficultyReady) {
      setQuizBusy(false);
      return;
    }
    try {
      let attempt: QuizAttempt;
      if (quizOffer.attemptId && quizOffer.quizId) {
        attempt = await api<QuizAttempt>(`/api/quizzes/${quizOffer.attemptId}/accept`, {
          method: "POST",
          body: JSON.stringify({ roomId: activeRoom.id, quizId: quizOffer.quizId, questionCount }),
        });
      } else {
        if (!quizOffer.documentId || !difficulty) {
          throw new Error("Choose a difficulty level for the document quiz.");
        }
        const generated = await api<{ offer: QuizOffer; attempt: QuizAttempt }>("/api/quizzes/generate", {
          method: "POST",
          body: JSON.stringify({
            roomId: activeRoom.id,
            documentId: quizOffer.documentId,
            difficulty,
          }),
        });
        attempt = await api<QuizAttempt>(`/api/quizzes/${generated.offer.attemptId}/accept`, {
          method: "POST",
          body: JSON.stringify({ roomId: activeRoom.id, quizId: generated.offer.quizId }),
        });
      }
      setQuizOffer(null);
      setActiveQuiz(attempt);
    } catch (error) {
      if (error instanceof ApiError) {
        const payload = error.payload as { documentStatus?: DocumentIndexReadiness["status"]; chunkCount?: number } | undefined;
        const reportedReadiness = quizReadinessFromConflict(error.status, payload?.documentStatus);
        const readiness = reportedReadiness === "ready" && (payload?.chunkCount ?? 0) < 1
          ? "indexing"
          : reportedReadiness;
        if (readiness && quizOffer.documentId) {
          setDocuments((current) => current.map((document) => document.id === quizOffer.documentId
            ? { ...document, status: readiness, chunkCount: payload?.chunkCount ?? 0 }
            : document));
          setQuizIndexTimedOut(false);
          setQuizError("");
          return;
        }
      }
      setQuizError(error instanceof Error ? error.message : "The quiz could not be opened. Check that the selected PDF finished indexing, then retry.");
    } finally {
      setQuizBusy(false);
    }
  }

  function checkDocumentQuizStatus() {
    if (!visibleQuizOffer?.documentId) return;
    setQuizIndexTimedOut(false);
    setDocuments((current) => current.map((document) => document.id === visibleQuizOffer.documentId
      ? { ...document, status: "indexing", chunkCount: 0 }
      : document));
    setQuizStatusCheckVersion((version) => version + 1);
  }

  async function dismissQuizOffer() {
    if (!quizOffer) return;
    try {
      if (quizOffer.attemptId && quizOffer.quizId) {
        await api<void>(`/api/quizzes/${quizOffer.attemptId}/decline`, {
          method: "POST",
          body: JSON.stringify({ roomId: quizOffer.roomId, quizId: quizOffer.quizId }),
        });
      }
      setQuizOffer(null);
      setNotice("You can keep chatting and take a quiz later.");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The quiz offer could not be dismissed.");
    }
  }

  async function submitQuiz(
    answers: Array<{ questionIndex: number; selectedOption: QuizOption | null }>,
    status: "COMPLETED" | "EXITED_EARLY",
    scoreAttempted: boolean,
  ): Promise<{ attempt: QuizAttempt; review: QuizReviewItem[]; unscored: boolean }> {
    if (!activeQuiz) throw new Error("No quiz attempt is active.");
    const result = await api<{
      attempt: QuizAttempt;
      review: QuizReviewItem[];
      unscored: boolean;
    }>(`/api/quizzes/${activeQuiz.attemptId}/submit`, {
      method: "POST",
      body: JSON.stringify({
        roomId: activeQuiz.roomId,
        quizId: activeQuiz.quizId,
        answers,
        status,
        scoreAttempted,
      }),
    });
    setActiveQuiz(result.attempt);
    if (scoreAttempted) {
      const history = await api<Message[]>(`/api/rooms/${activeQuiz.roomId}/messages`);
      setMessages((current) => appendMessage(current, history));
    }
    return result;
  }

  function sendMessage(event?: { preventDefault: () => void }) {
    event?.preventDefault();
    if (!message.trim() || !activeRoom || sending) return;
    if (!socket?.connected) {
      setNotice("Chat is reconnecting. Please try again in a moment.");
      return;
    }
    setSending(true);
    socket.timeout(10_000).emit("send-message", { roomId: activeRoom.id, content: message.trim(), message_type: "CHAT" }, (error: Error | null, result: { error?: string }) => {
      if (error) setNotice("The message could not be sent. Please try again.");
      else if (result.error) setNotice(result.error);
      setSending(false);
    });
    setMessage("");
  }

  function streamAnswer(event: FormEvent) {
    event.preventDefault();
    if (!activeRoom || !question.trim() || isStreaming) return;
    const prompt = question.trim();
    setQuestion("");
    setQuizOffer(null);
    if (
      selectedDocumentId
      && /\b(?:quiz me|quizzed on|test me|make (?:me )?(?:a )?quiz|generate (?:a )?quiz|mcq|multiple.choice questions|quiz on (?:the )?(?:pdf|document|material|topic|course|this))\b/i.test(prompt)
    ) {
      setQuizError("");
      setQuizIndexTimedOut(false);
      setQuizOffer({
        roomId: activeRoom.id,
        userId: user?.id ?? "",
        documentId: selectedDocumentId,
        mode: "general",
        reason: "requested",
      });
      return;
    }
    setAnswer("");
    setSources([]);
    setBeyondPdfExplanation("");
    setIsStreaming(true);
    setHasStreamingToken(false);
    setNotice("");
    const useSocket = Boolean(socket?.connected);
    let pending = "";
    apiRequest("/api/ai/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        roomId: activeRoom.id,
        question: prompt,
        message_type: "RAG",
        forceExplain: forceBeyondPdf,
      }),
    }).then(async (response) => {
      if (!response.ok || !response.body) throw new Error((await response.json()).error ?? "Copilot is unavailable");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const consume = (chunk: string) => {
        pending += chunk;
        const frames = pending.split("\n\n");
        pending = frames.pop() ?? "";
        for (const frame of frames) {
          const line = frame.split("\n").find((entry) => entry.startsWith("data: "));
          if (!line || line === "data: [DONE]") continue;
          try {
            const event = JSON.parse(line.slice(6)) as {
              type?: string;
              text?: string;
              sources?: PageAnchor[];
              requestId?: string;
              userId?: string;
              beyond_pdf_explanation?: string | null;
              cross_question?: string | null;
              trigger_reason?: string | null;
              explanation_error?: string;
              pending_check_error?: string;
              understanding_status?: UnderstandingStatus;
              understanding_feedback?: string;
              quiz_offer?: QuizOffer;
              quiz_offer_error?: string;
              follow_up_nudge?: string | null;
              action?: "clarification" | "skipped" | "in_progress" | "persistence_error";
              private_answer?: string;
              attempt_count?: number;
              attempts_remaining?: number;
              loop_closed?: boolean;
              roomId?: string;
            };
            if (!useSocket && event.type === "token" && event.text) {
              setAnswer((current) => current + event.text);
              setHasStreamingToken(true);
            } else if (!useSocket && event.type === "sources" && event.sources) {
              setSources(event.sources);
            } else if (
              !useSocket
              && event.type === "explanation"
              && event.requestId
              && typeof event.beyond_pdf_explanation === "string"
              && event.beyond_pdf_explanation.trim()
            ) {
              setBeyondPdfExplanation(event.beyond_pdf_explanation);
              setSupplementaryExplanations((current) => [
                ...current.filter((item) => item.requestId !== event.requestId),
                {
                  requestId: event.requestId!,
                  userId: user?.id ?? "",
                  text: event.beyond_pdf_explanation!,
                  triggerReason: event.trigger_reason ?? null,
                  crossQuestion: event.cross_question ?? null,
                },
              ].slice(-30));
              if (event.pending_check_error) setNotice(event.pending_check_error);
            } else if (!useSocket && event.type === "understanding") {
              const feedback = toUnderstandingFeedback(
                event,
                activeRoom.id,
                user?.id ?? "",
              );
              if (feedback) {
                setUnderstandingFeedback((current) => [
                  ...current.filter((item) => item.requestId !== feedback.requestId),
                  feedback,
                ].slice(-30));
              }
              if (event.quiz_offer) setQuizOffer(event.quiz_offer);
              if (event.quiz_offer_error) setNotice(event.quiz_offer_error);
            } else if (!useSocket && event.type === "cross-question-clarification") {
              if (event.requestId && event.private_answer) {
                setPrivateClarifications((current) => [
                  ...current.filter((item) => item.requestId !== event.requestId),
                  {
                    requestId: event.requestId!,
                    roomId: event.roomId ?? activeRoom.id,
                    userId: event.userId ?? user?.id ?? "",
                    text: event.private_answer!,
                    crossQuestion: event.cross_question ?? null,
                    attemptsRemaining: event.attempts_remaining ?? 0,
                  },
                ].slice(-30));
              }
            } else if (!useSocket && event.type === "cross-question-state") {
              if (event.action === "skipped") setNotice("Understanding check skipped.");
              if (event.action === "in_progress") {
                setNotice("Your understanding check is already being evaluated.");
              }
              if (event.action === "persistence_error") {
                setNotice(event.understanding_feedback ?? "The understanding check could not be saved.");
              }
            } else if (event.type === "explanation" && event.explanation_error) {
              setNotice(event.explanation_error);
            } else if (event.type === "error") {
              setNotice(event.text ?? "The AI copilot could not complete that answer.");
            }
          } catch (error) {
            console.error("Could not parse AI stream event:", error);
          }
        }
      };
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          consume(decoder.decode());
          if (pending) consume(`${pending}\n\n`);
          break;
        }
        consume(decoder.decode(value, { stream: true }));
      }
      reader.releaseLock();
    }).catch((error: Error) => setNotice(error.message)).finally(() => setIsStreaming(false));
  }

  if (!token) return <AuthScreen mode={authMode} setMode={setAuthMode} onSubmit={authenticate} error={authError} busy={busy} />;
  if (adminDashboardOpen) {
    if (isAdmin === null) return <main className="usage-dashboard"><div className="usage-loading"><LoaderCircle className="spin" size={18} /> Checking administrator access…</div></main>;
    if (!isAdmin) return <main className="usage-dashboard"><div className="usage-error" role="alert">Administrator access is required to view usage.</div><button className="usage-back" onClick={closeUsageDashboard}><ChevronDown size={16} /> Back to StudySpace</button></main>;
    return <main className="app-shell theme-light"><AdminUsageDashboard onBack={closeUsageDashboard} /></main>;
  }

  return (
    <main className={`app-shell ${dark ? "theme-dark" : "theme-light"}`}>
      <header className="topbar">
        <div className="brand"><div className="brand-mark"><GraduationCap size={19} /></div><span>study<span className="brand-accent">space</span></span></div>
        <div className="course-context"><span className="context-dot" /> {activeRoom?.name ?? "Your study space"} <ChevronDown size={15} /></div>
        <div className="top-actions">
          <span className="live-pill"><i /> Live session</span>
          <div className="notification-menu">
            <button className="icon-button notification-button" aria-label="Room invitations" aria-expanded={showInvites} onClick={() => setShowInvites((value) => !value)}>
              <Bell size={17} />
              {invites.length > 0 && <span className="notification-count">{invites.length}</span>}
            </button>
            <AnimatePresence>
              {showInvites && <motion.div className="invite-popover" initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }}>
                <div className="popover-heading">Room invitations <button className="subtle-icon" onClick={() => setShowInvites(false)} aria-label="Close invitations"><X size={15} /></button></div>
                {invites.length ? invites.map((invite) => <div className="invite-notification" key={invite.id}>
                  <p><strong>{invite.invitedBy.name}</strong> invited you to <strong>{invite.room.name}</strong>.</p>
                  <button className="button-primary" disabled={acceptingInviteId !== null} onClick={() => acceptInvite(invite)}>
                    {acceptingInviteId === invite.id ? <LoaderCircle className="spin" size={14} /> : <Check size={14} />} Accept
                  </button>
                </div>) : <p className="empty-small invite-empty">No pending room invitations.</p>}
              </motion.div>}
            </AnimatePresence>
          </div>
          <button className="icon-button" aria-label="Toggle color theme" onClick={() => setDark((value) => !value)}><Settings2 size={17} /></button>
          <button className="profile-button" onClick={signOut} title="Sign out"><span className="avatar avatar-self">{user?.name?.slice(0, 1).toUpperCase()}</span><span className="profile-name">{user?.name}</span><LogOut size={15} /></button>
        </div>
      </header>
      <div className="workspace">
        <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
          <div className="sidebar-heading"><span>YOUR WORKSPACE</span><button className="subtle-icon" onClick={() => setMenuOpen((v) => !v)} aria-label="Close menu"><X size={16} /></button></div>
          <div className="workspace-label"><div className="workspace-icon"><BookOpen size={16} /></div><div><strong>Study rooms</strong><small>Collaborate & learn</small></div><button className="subtle-icon add-room" onClick={() => setMenuOpen((v) => !v)} aria-label="Create room"><Plus size={17} /></button></div>
          <div className="room-list">
            {memberships.map(({ room, role }) => <button key={room.id} className={`room-link ${activeRoom?.id === room.id ? "room-selected" : ""}`} onClick={() => { setActiveRoom(room); setMenuOpen(false); }}><span className="room-emoji">{room.name.slice(0, 1).toUpperCase()}</span><span className="room-link-name">{room.name}</span>{role === "ADMIN" && <span className="admin-marker">you</span>}</button>)}
            {roomsLoading && <div className="loading-inline"><LoaderCircle className="spin" size={15} /> Loading study rooms...</div>}
            {!roomsLoading && !memberships.length && <p className="empty-small">No rooms yet. Create your first study room.</p>}
          </div>
          <form className="join-room-form" onSubmit={joinRoom}>
            <label htmlFor="room-id-input"><Users size={13} /> Join with a room ID</label>
            <div>
              <input id="room-id-input" value={roomIdInput} onChange={(event) => setRoomIdInput(event.target.value)} placeholder="Paste room ID" aria-label="Room ID" required />
              <button type="submit" disabled={!roomIdInput.trim() || joiningRoom} aria-label="Join room">{joiningRoom ? <LoaderCircle className="spin" size={14} /> : "Join"}</button>
            </div>
          </form>
          <AnimatePresence>
            {menuOpen && <motion.form className="create-room" onSubmit={createRoom} initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }}><input name="roomName" placeholder="e.g. Biology 201" required minLength={2} maxLength={80} /><button className="button-primary" type="submit"><Plus size={15} /> Create room</button></motion.form>}
          </AnimatePresence>
          <div className="sidebar-bottom"><div className="sidebar-help"><CircleHelp size={16} /><span>Need a hand?</span><ChevronDown size={14} /></div><div className="user-mini"><span className="avatar avatar-self">{user?.name?.slice(0, 1).toUpperCase()}</span><div><strong>{user?.name}</strong><small>Student account</small></div><button className="subtle-icon" onClick={signOut} aria-label="Sign out"><LogOut size={15} /></button></div></div>
        </aside>

        <section className="document-pane">
          <div className="pane-heading"><div><span className="eyebrow">COURSE MATERIAL</span><h2>Lecture notes</h2></div><div className="document-actions"><button className="icon-button quiz-trigger" title="Create a whole-document quiz" onClick={() => { if (activeRoom && selectedDocumentId && user) { setQuizError(""); setQuizIndexTimedOut(false); setQuizOffer({ roomId: activeRoom.id, userId: user.id, documentId: selectedDocumentId, mode: "general", reason: "requested" }); } }} disabled={!activeRoom || !selectedDocumentId}><CircleHelp size={16} /></button><button className="icon-button" title="Upload document (room admins)" onClick={() => uploadRef.current?.click()} disabled={!activeRoom || roomMembership?.role !== "ADMIN" || uploading}>{uploading ? <LoaderCircle className="spin" size={17} /> : <Plus size={17} />}</button><input ref={uploadRef} type="file" accept=".pdf,.txt,.md" hidden onChange={uploadDocument} /></div></div>
          {uploading && <div className="upload-progress"><LoaderCircle className="spin" size={15} /> Uploading and indexing course material...</div>}
          {uploadFeedback && <div className="upload-duplicate-feedback" role="status">{uploadFeedback}{duplicateFileOverride && <button type="button" disabled={uploading} onClick={() => { const file = duplicateFileOverride; setDuplicateFileOverride(null); void uploadDocument(undefined, true, file); }}>Upload anyway</button>}</div>}
          <div className="document-card">
            {selectedDocumentId && documentUrl ? <iframe className="document-preview" src={documentUrl} title={documents.find((document) => document.id === selectedDocumentId)?.filename ?? "Course material"} /> : <div className="document-cover"><div className="cover-orb" /><div className="cover-tag">WEEK 04 · LECTURE</div><div className="cover-title">The science<br />of learning</div><div className="cover-rule" /><div className="cover-subtitle">Memory, focus & the brain</div><div className="cover-footer">STUDYSPACE COURSE MATERIALS</div></div>}
            <div className="document-meta"><div className="file-icon"><FileText size={17} /></div><div><strong>{documents.find((document) => document.id === selectedDocumentId)?.filename ?? "Lecture notes"}</strong><span>{selectedDocumentId ? "Room course material" : "Study materials appear here"}</span></div><button className="subtle-icon" aria-label="Document options"><ChevronDown size={15} /></button></div>
          </div>
          <div className="materials-title">IN THIS ROOM <span>{documents.length}</span></div>
          {documentsLoading ? <div className="loading-inline"><LoaderCircle className="spin" size={15} /> Loading course materials...</div> : documents.length ? <div className="uploaded-documents">{documents.map((document) => { const duplicateName = documents.filter((item) => item.filename === document.filename).length > 1; return <div className="uploaded-document-row" key={document.id}><button className={`uploaded-document ${selectedDocumentId === document.id ? "document-selected" : ""}`} onClick={() => setSelectedDocumentId(document.id)}><div className="file-icon"><FileText size={15} /></div><div><strong>{document.filename}{duplicateName ? ` #${document.id.slice(-4)}` : ""}</strong><span>Added {new Date(document.createdAt).toLocaleDateString()}</span></div></button>{roomMembership?.role === "ADMIN" && <button className="subtle-icon delete-document" onClick={() => confirmDeleteDocument(document)} aria-label={`Delete ${document.filename}`} title="Delete course material"><Trash2 size={14} /></button>}</div>; })}</div> : <div className="no-materials"><FileText size={20} /><span>Shared files will show up here</span></div>}
          <div className="document-footer"><span className="secure-icon"><Check size={12} /></span> Your materials are private to this room</div>
        </section>

        <section className="chat-pane">
          <div className="chat-header"><div className="chat-title-wrap"><button className="mobile-menu icon-button" aria-label="Open rooms" onClick={() => setMenuOpen((v) => !v)}><Menu size={18} /></button><div><h1>{activeRoom?.name ?? "Welcome to Studyspace"}</h1><p><span className="online-dot" /> {members.length} studying now <span className="header-divider">·</span> Focus room</p></div></div><div className="chat-controls">{activeRoom && isAdmin && <button className={`icon-button ${showRoomUsage ? "active-control" : ""}`} title="Token usage" aria-label="Token usage" onClick={() => void toggleRoomUsage()}><Coins size={17} /></button>}{activeRoom && <button className={`icon-button ${showRecap ? "active-control" : ""}`} title="Room recap and catch me up" aria-label="Room recap and catch me up" onClick={openRecap}><BookOpen size={17} /></button>}{activeRoom && <button className="icon-button" title="Room details and share link" aria-label="Room details and share link" onClick={() => setShowRoomDetails(true)}><Info size={17} /></button>}<button className={`icon-button ${showNotes ? "active-control" : ""}`} title="Collaborative room notes" onClick={() => setShowNotes((value) => !value)}><FileText size={17} /></button><button className="member-count" onClick={() => setShowMembers((v) => !v)}><Users size={15} /> {members.length} <div className="avatar-stack">{members.slice(0, 3).map((person, index) => <span className={`avatar-stack-item color-${index}`} key={person.id}>{person.name.slice(0, 1).toUpperCase()}</span>)}</div></button><button className={`icon-button ${showCopilot ? "active-control" : ""}`} onClick={() => setShowCopilot((v) => !v)} title="Toggle AI copilot"><Bot size={18} /></button></div></div>
          {showRoomUsage && activeRoom && <div className="room-usage-card"><div className="room-usage-heading"><strong>Token usage · {activeRoom.name}</strong><button className="subtle-icon" onClick={() => setShowRoomUsage(false)} aria-label="Close token usage"><X size={14} /></button></div>{roomUsageLoading ? <span className="usage-inline"><LoaderCircle className="spin" size={14} /> Loading room totals…</span> : roomUsageError ? <p className="usage-inline-error">{roomUsageError}</p> : roomUsage && <><div className="room-usage-stats"><span><small>Input</small><b>{roomUsage.totals.inputTokens.toLocaleString()}</b></span><span><small>Output</small><b>{roomUsage.totals.outputTokens.toLocaleString()}</b></span><span><small>Estimated USD</small><b>${roomUsage.totals.estimatedUsd.toFixed(4)}</b></span></div><button className="room-usage-link" onClick={openUsageDashboard}>Open admin usage dashboard <span>→</span></button></>}</div>}
          {roomMembership && <div className="room-actions">{roomMembership.role === "ADMIN" && <button onClick={() => { setInviteEmail(""); setInviteCandidate(null); setInviteFeedback(""); setInviteSent(false); setShowInviteModal(true); }} title="Invite a registered user"><UserPlus size={14} /> Invite user</button>}<button onClick={confirmRoomExit} title={roomMembership.role === "ADMIN" ? "Delete room" : "Leave room"}><LogOut size={14} /> {roomMembership.role === "ADMIN" ? "Delete room" : "Leave room"}</button>{roomMembership.role === "ADMIN" && <button onClick={confirmClearHistory} title="Clear room chat history"><Trash2 size={14} /> Clear history</button>}</div>}
          <div className="session-banner"><span className="banner-icon"><Sparkles size={15} /></span><span><strong>Make this a focused session.</strong> Share what you’re working on and learn together.</span><button onClick={() => setNotice("Focus session started. You're all set!")}>Start focus <span>→</span></button></div>
          <AnimatePresence>
            {visibleQuizOffer && <motion.div className="quiz-offer-card" initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}>
              <div className="quiz-offer-copy">
                <strong>{visibleQuizOffer.mode === "followup" ? "A quick quiz is ready" : "Ready to check your document coverage?"}</strong>
                <span>{visibleQuizOffer.mode === "followup" ? "Choose a 1, 2, or 3 question follow-up quiz, or skip and keep chatting." : visibleQuizOffer.attemptId ? `Your ${visibleQuizOffer.difficulty ?? "document"} quiz is ready when you are.` : visibleQuizOffer.reason === "coverage" ? "You have covered at least 75% of this document in the session." : "Choose a difficulty for a 10-question quiz on this document."}</span>
              </div>
              {quizError && <p className="quiz-error" role="alert">{quizError}</p>}
              {visibleQuizOffer.mode === "followup" ? (
                <div className="quiz-difficulty-actions" aria-label="Choose follow-up quiz length">
                  {([1, 2, 3] as const)
                    .filter((count) => count <= (visibleQuizOffer.totalQuestions ?? 3))
                    .map((count) => <button key={count} disabled={quizBusy} onClick={() => startOfferedQuiz(undefined, count)}>{count} {count === 1 ? "question" : "questions"}</button>)}
                </div>
              ) : visibleQuizOffer.attemptId ? (
                <button className="button-primary" disabled={quizBusy} onClick={() => startOfferedQuiz()}>
                  {quizBusy ? <LoaderCircle className="spin" size={14} /> : <Check size={14} />} Take quiz
                </button>
              ) : quizDifficultyReady ? (
                <div className="quiz-difficulty-actions">
                  {(["easy", "medium", "hard"] as const).map((difficulty) => (
                    <button key={difficulty} disabled={quizBusy} onClick={() => startOfferedQuiz(difficulty)}>{quizBusy ? "Generating…" : difficulty}</button>
                  ))}
                </div>
              ) : (
                <div className="quiz-indexing-state" role="status" aria-live="polite">
                  {quizIndexTimedOut || quizDocumentStatus === "failed" ? (
                    <span>{quizDocumentStatus === "failed" ? "PDF indexing failed. Re-upload or re-index this document before starting a quiz." : "Indexing is taking longer than expected. Check again, or re-upload/re-index if it remains unavailable."}</span>
                  ) : (
                    <span><LoaderCircle className="spin" size={14} /> Indexing passages... Quiz difficulty will unlock automatically.</span>
                  )}
                  <button className="quiz-text-action" onClick={checkDocumentQuizStatus}>Check status</button>
                </div>
              )}
              <button className="quiz-text-action" disabled={quizBusy} onClick={dismissQuizOffer}>Skip / continue chatting</button>
            </motion.div>}
          </AnimatePresence>
          <div className="chat-body">
            {!activeRoom ? <div className="welcome-empty"><div className="empty-icon"><MessageCircle size={24} /></div><h2>Your next great study session starts here</h2><p>Create a room or join a study group to chat, share resources, and ask the AI copilot questions.</p><button className="button-primary" onClick={() => setMenuOpen(true)}><Plus size={16} /> Create a study room</button></div> : showNotes ? <div className="room-notes"><div><strong>Shared room notes</strong><span>Changes sync live with everyone in this room.</span></div><textarea value={notes} onChange={(event) => updateNotes(event.target.value)} maxLength={20000} placeholder="Capture ideas, questions, and key takeaways together..." /><span className="notes-count">{notes.length.toLocaleString()} / 20,000 characters</span></div> :
              historyLoading ? <div className="loading-state"><LoaderCircle className="spin" size={20} /><span>Loading room history...</span></div> :
              messages.length === 0 && !Object.keys(aiStreams).length ? <div className="chat-empty"><div className="empty-icon"><MessageCircle size={21} /></div><strong>Start the conversation</strong><span>Say hi or share what you’re studying today.</span></div> :
              <>
                {messages.map((item) => {
                  const messageType = item.message_type ?? item.messageType ?? "CHAT";
                  const isAssistant = item.role === "ASSISTANT";
                  const isOwn = !isAssistant && item.user?.id === user?.id;
                  const author = messageType === "QUIZ_REVIEW" ? "Your quiz review" : isAssistant ? "Study Copilot" : isOwn ? "You" : item.user?.name ?? "Former member";
                  const checkOwner = isAssistant && messageType === "UNDERSTANDING_CHECK" ? item.user?.name ?? "Room participant" : null;
                  const peerRespondent = messageType === "UNDERSTANDING_CHECK" && typeof item.metadata?.respondentName === "string"
                    ? item.metadata.respondentName
                    : null;
                  const questionTurnId = item.questionTurnId ?? (typeof item.metadata?.questionTurnId === "string" ? item.metadata.questionTurnId : null);
                  const pageAnchors = readPageAnchors(item.metadata);
                  const sourceStatus = item.metadata?.sourceStatus;
                  return (
                    <motion.article
                      className={`message-row ${isOwn ? "message-own" : ""} ${isAssistant ? "message-assistant" : ""} message-type-${messageType.toLowerCase()} ${questionTurnId === highlightedCheckTurn ? "recap-check-highlight" : ""}`}
                      key={item.id}
                      data-question-turn-id={messageType === "UNDERSTANDING_CHECK" ? questionTurnId ?? undefined : undefined}
                      data-message-type={messageType}
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                    >
                      <span className={`avatar ${isAssistant ? "avatar-ai" : isOwn ? "avatar-self" : "avatar-other"}`}>
                        {isAssistant ? <Bot size={15} /> : item.user?.name.slice(0, 1).toUpperCase() ?? "?"}
                      </span>
                      <div className="message-content">
                        <div className="message-meta">
                          <strong>{author}</strong>
                          <span className={`message-type-badge badge-${messageType.toLowerCase()}`}>{messageTypeLabel(messageType)}</span>
                          {checkOwner && <span className="check-attribution">For {checkOwner}</span>}
                          {peerRespondent && isAssistant && <span className="check-attribution">Peer answer by {peerRespondent}</span>}
                          {messageType === "UNDERSTANDING_CHECK" && questionTurnId && <span className="check-turn-reference">Turn {questionTurnId.slice(0, 8)}</span>}
                          <time>{displayTime(item.createdAt)}</time>
                        </div>
                        <div className="message-bubble"><MarkdownContent content={item.content} /></div>
                        {(messageType === "RAG" || messageType === "SUPPLEMENTARY_EXPLANATION") && (
                          <PageAnchorBadges anchors={messageType === "SUPPLEMENTARY_EXPLANATION" ? [] : pageAnchors} sourceStatus={messageType === "SUPPLEMENTARY_EXPLANATION" ? "supplementary_only" : sourceStatus} />
                        )}
                      </div>
                    </motion.article>
                  );
                })}
                {Object.values(aiStreams).map((stream) => <motion.article className={`message-row message-assistant message-type-${stream.messageType.toLowerCase()}`} key={stream.requestId} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}><span className="avatar avatar-ai"><Bot size={15} /></span><div className="message-content"><div className="message-meta"><strong>Study Copilot</strong><span className={`message-type-badge badge-${stream.messageType.toLowerCase()}`}>{messageTypeLabel(stream.messageType)}</span><time>{stream.answer ? "Responding..." : "Thinking..."}</time></div><div className="message-bubble">{stream.answer ? <MarkdownContent content={stream.answer} /> : <div className="thinking-inline"><LoaderCircle className="spin" size={14} /> Copilot is thinking...</div>}</div></div></motion.article>)}
              </>}
            {typing && <div className="typing-row"><span className="typing-dot" /><span>{typing} is typing</span><span className="typing-ellipsis"><i /><i /><i /></span></div>}
            <div ref={endRef} />
          </div>
          <div className="composer-wrap"><form className="composer" onSubmit={sendMessage}><textarea value={message} onChange={(event) => { setMessage(event.target.value); if (activeRoom) socket?.emit("typing", { roomId: activeRoom.id }); }} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(event); } }} placeholder={activeRoom ? `Message ${activeRoom.name}...` : "Create a room to start chatting"} disabled={!activeRoom || sending} rows={1} /><div className="composer-actions"><span>Press <kbd>↵</kbd> to send · <kbd>⇧ ↵</kbd> for a new line</span><button type="submit" className="send-button" disabled={!message.trim() || !activeRoom || sending} aria-label="Send message">{sending ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}</button></div></form><div className="composer-note"><Sparkles size={12} /> Be curious, be kind. This is a space to learn together.</div></div>
        </section>

        <AnimatePresence>
          {showCopilot && <motion.aside className="copilot-pane" initial={{ width: 0, opacity: 0 }} animate={{ width: 320, opacity: 1 }} exit={{ width: 0, opacity: 0 }} transition={{ duration: 0.22 }}><div className="copilot-inner"><div className="copilot-heading"><div className="copilot-icon"><Sparkles size={16} /></div><div><strong>AI Copilot</strong><span>Your study companion</span></div><button className="subtle-icon" onClick={() => setShowCopilot(false)} aria-label="Close copilot"><X size={16} /></button></div><div className="copilot-status"><span className="status-sparkle"><Sparkles size={13} /></span><span>{isStreaming ? hasStreamingToken ? "Copilot is responding..." : "Copilot is thinking..." : "Ready when you are"}</span>{isStreaming ? <LoaderCircle className="spin" size={13} /> : <span className="status-indicator" />}</div><div className="copilot-content">{answer ? <motion.div className="ai-answer" initial={{ opacity: 0 }} animate={{ opacity: 1 }}><div className="ai-answer-label"><span><Bot size={14} /> STUDY COPILOT</span><button className="subtle-icon" onClick={() => navigator.clipboard?.writeText(answer)} title="Copy answer"><Check size={14} /></button></div><div className="answer-markdown"><MarkdownContent content={answer} /><span className="stream-cursor" /></div>{sources.length > 0 && <div className="sources-list"><strong>Sources</strong>{sources.map((source, index) => <span key={`${source.filename}-${index}`}><FileText size={13} /> {source.filename} · p. {source.page}</span>)}</div>}{beyondPdfExplanation && <div className="supplementary-explanation"><strong>Supplementary context · beyond the PDF</strong><MarkdownContent content={beyondPdfExplanation} /></div>}</motion.div> : <div className="copilot-welcome"><div className="copilot-illustration"><div className="illustration-orbit orbit-one" /><div className="illustration-orbit orbit-two" /><div className="illustration-center"><Sparkles size={23} /></div><span className="orbit-star star-one">✦</span><span className="orbit-star star-two">✧</span></div><span className="eyebrow">YOUR PERSONAL STUDY GUIDE</span><h3>What are we learning today?</h3><p>Ask a question about your course material. I’ll help you break it down.</p><div className="suggestion-list"><button onClick={() => setQuestion("Can you summarize the key concepts?")}>✦ &nbsp; Summarize key concepts</button><button onClick={() => setQuestion("Quiz me on the important ideas")}>⌁ &nbsp; Quiz me on this topic</button></div></div>}</div><form className="copilot-composer" onSubmit={streamAnswer}><textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask anything about your materials..." rows={2} disabled={!activeRoom || isStreaming} /><label className="beyond-pdf-toggle"><input type="checkbox" checked={forceBeyondPdf} onChange={(event) => setForceBeyondPdf(event.target.checked)} disabled={isStreaming} /> Add a separate explanation beyond the PDF</label><div><span><Sparkles size={12} /> AI can make mistakes</span><button type="submit" disabled={!question.trim() || !activeRoom || isStreaming} aria-label="Ask copilot">{isStreaming ? <LoaderCircle className="spin" size={15} /> : <Send size={15} />}</button></div></form><div className="copilot-bottom"><span className="ai-orb-small"><Sparkles size={12} /></span><span>PDF answer and extra context stay separate</span><button className="subtle-icon"><Settings2 size={14} /></button></div></div></motion.aside>}
        </AnimatePresence>
      </div>
      <AnimatePresence>{showRecap && activeRoom && <motion.div className="recap-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setShowRecap(false)}>
        <motion.aside className="recap-panel" role="dialog" aria-modal="true" aria-labelledby="room-recap-title" initial={{ x: 24, opacity: 0 }} animate={{ x: 0, opacity: 1 }} exit={{ x: 24, opacity: 0 }} onClick={(event) => event.stopPropagation()}>
          <div className="recap-heading"><div><span className="eyebrow">ROOM RECAP</span><h2 id="room-recap-title">{activeRoom.name}</h2></div><button className="subtle-icon" onClick={() => setShowRecap(false)} aria-label="Close room recap"><X size={17} /></button></div>
          {recapError && <div className="recap-error" role="alert">{recapError}</div>}
          {recapLoading ? <div className="recap-loading"><LoaderCircle className="spin" size={17} /> Gathering room activity…</div> : roomRecap ? <div className="recap-content">
            <section className="recap-section"><div className="recap-section-title"><h3>Catch Me Up</h3><button className="button-primary recap-generate" disabled={catchUpLoading} onClick={generateCatchUp}>{catchUpLoading ? <LoaderCircle className="spin" size={13} /> : <Sparkles size={13} />} {catchUpResult ? "Refresh summary" : "Generate summary"}</button></div>
              {catchUpResult ? <div className="recap-summary"><p>{catchUpResult.summary}</p>{catchUpResult.mode === "deterministic" && <span className="recap-mode-badge">Quick summary · {catchUpResult.fallbackReason === "rate_limited" ? "AI is rate limited" : "AI unavailable"}</span>}</div> : <p className="recap-hint">Generate a short summary of recent explanations, sources, and suggested next steps.</p>}
              {roomRecap.suggestedNext.length > 0 && <div className="recap-next-steps"><strong>Suggested next</strong>{roomRecap.suggestedNext.map((step) => <span key={`${step.reason}-${step.label}`}>{step.label}</span>)}</div>}
            </section>
            <section className="recap-section"><h3>Topics &amp; Sources Covered</h3>
              {roomRecap.coveredTopics.length ? roomRecap.coveredTopics.map((topic, index) => <article className="recap-topic" key={`${topic.questionTurnId ?? topic.label}-${index}`}><strong>{topic.label}</strong><p>{topic.snippet}</p><div className="recap-chips">{roomRecap.sources.filter((source) => topic.questionTurnIds.some((turnId) => source.questionTurnIds.includes(turnId))).map((source) => <span className="recap-chip" key={source.anchor_id ?? `${source.filename}:${source.page}`}>{source.filename} · p. {source.page}{source.section ? ` · ${source.section}` : ""}</span>)}</div></article>) : <p className="recap-empty">No completed explanations yet.</p>}
              {!roomRecap.sources.length && roomRecap.documents.length > 0 && <div className="recap-chips">{roomRecap.documents.map((document) => <span className="recap-chip" key={document.id}>{document.filename}</span>)}</div>}
            </section>
            <section className="recap-section"><h3>Your Open Checks</h3>
              {roomRecap.openChecks.length ? roomRecap.openChecks.map((check, index) => <button className="recap-check" key={check.question_turn_id ?? index} disabled={!check.question_turn_id} onClick={() => check.question_turn_id && jumpToCheck(check.question_turn_id)}><strong>{check.prompt || check.topic || "Open understanding check"}</strong><span>{check.question_turn_id ? `Turn ${check.question_turn_id.slice(0, 8)}` : "Active check"} · {check.attempt_count ?? 0}/{check.attempts ?? 0} attempts</span></button>) : <p className="recap-empty">You have no active checks.</p>}
            </section>
            <section className="recap-section"><h3>Group Weak Spots</h3>
              {roomRecap.groupWeakSpots.length ? roomRecap.groupWeakSpots.map((spot) => <article className="recap-weak-spot" key={spot.label}><strong>{spot.label}</strong><span>{spot.missedChecks} missed responses{spot.averageQuizScore !== null ? ` · ${spot.averageQuizScore}% average quiz score` : ""}</span>{spot.pages.length > 0 && <small>{spot.pages.join(" · ")}</small>}</article>) : <p className="recap-empty">No repeated quiz or understanding-check gaps recorded.</p>}
            </section>
            <p className="recap-activity">{roomRecap.activity.completedExplanations} explanations · {roomRecap.activity.completedQuizAttempts} completed quizzes · {roomRecap.activity.activeDocuments} documents</p>
          </div> : !recapError ? <p className="recap-empty">This room has no recap data yet.</p> : null}
        </motion.aside>
      </motion.div>}</AnimatePresence>
      <AnimatePresence>{showMembers && <motion.div className="members-popover" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }}><div className="popover-heading">In this room <button className="subtle-icon" onClick={() => setShowMembers(false)}><X size={15} /></button></div>{members.map((person) => <div className="member-line" key={person.id}><span className="avatar avatar-other">{person.name.slice(0, 1).toUpperCase()}</span><span>{person.name}{person.id === user?.id ? " (you)" : ""}</span><i /></div>)}{!members.length && <span className="empty-small">No one else is here just yet.</span>}</motion.div>}</AnimatePresence>
      <AnimatePresence>{showRoomDetails && activeRoom && <motion.div className="invite-modal-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setShowRoomDetails(false)}>
        <motion.section className="invite-modal room-details-modal" role="dialog" aria-modal="true" aria-labelledby="room-details-title" initial={{ opacity: 0, y: 12, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 12, scale: 0.98 }} onClick={(event) => event.stopPropagation()}>
          <div className="invite-modal-heading"><div><span className="eyebrow">SHARE YOUR STUDY SPACE</span><h2 id="room-details-title">Room details</h2></div><button className="subtle-icon" onClick={() => setShowRoomDetails(false)} aria-label="Close room details"><X size={17} /></button></div>
          <div className="room-details-name"><span className="room-emoji">{activeRoom.name.slice(0, 1).toUpperCase()}</span><div><strong>{activeRoom.name}</strong><span>Share this room ID or link to invite someone to join.</span></div></div>
          <label className="room-id-label" htmlFor="active-room-id">Room ID</label>
          <div className="room-id-value" id="active-room-id">{activeRoom.id}</div>
          <button className="button-primary room-link-copy" onClick={copyRoomLink}>{roomLinkCopied ? <Check size={15} /> : <Copy size={15} />}{roomLinkCopied ? "Copied!" : "Copy Room Link"}</button>
        </motion.section>
      </motion.div>}</AnimatePresence>
      <AnimatePresence>{showInviteModal && activeRoom && <motion.div className="invite-modal-backdrop" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setShowInviteModal(false)}>
        <motion.section className="invite-modal" role="dialog" aria-modal="true" aria-labelledby="invite-title" initial={{ opacity: 0, y: 12, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 12, scale: 0.98 }} onClick={(event) => event.stopPropagation()}>
          <div className="invite-modal-heading"><div><span className="eyebrow">STUDY TOGETHER</span><h2 id="invite-title">Invite to {activeRoom.name}</h2></div><button className="subtle-icon" onClick={() => setShowInviteModal(false)} aria-label="Close invite dialog"><X size={17} /></button></div>
          <form onSubmit={sendInvite}>
            <label htmlFor="invite-email">Account email</label>
            <input id="invite-email" type="email" autoComplete="email" autoFocus required value={inviteEmail} onChange={(event) => { setInviteEmail(event.target.value); setInviteFeedback(""); setInviteSent(false); }} placeholder="Enter the email used to sign up" />
            <div className={`invite-lookup invite-lookup-${inviteLookup}`} aria-live="polite">
              {inviteLookup === "searching" && <><LoaderCircle className="spin" size={14} /> Searching registered accounts...</>}
              {inviteLookup === "invalid" && "Enter a valid email address to search."}
              {inviteLookup === "found" && inviteCandidate && <><Check size={14} /> User found: {inviteCandidate.name} ({inviteCandidate.email})</>}
              {inviteLookup === "not-found" && "No registered user found with that email."}
              {inviteLookup === "error" && inviteFeedback}
            </div>
            {inviteFeedback && inviteLookup !== "error" && <div className={inviteSent ? "invite-feedback invite-success" : "invite-feedback invite-error"} aria-live="polite">{inviteFeedback}</div>}
            <div className="invite-modal-actions"><button type="button" className="invite-cancel" onClick={() => setShowInviteModal(false)}>Cancel</button><button type="submit" className="button-primary" disabled={!inviteCandidate || inviteBusy || inviteSent}>{inviteBusy ? <LoaderCircle className="spin" size={15} /> : <UserPlus size={15} />} Send invite</button></div>
          </form>
        </motion.section>
      </motion.div>}</AnimatePresence>
      <AnimatePresence>{notice && <motion.div className="toast" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 16 }}>{notice}<button onClick={() => setNotice("")}><X size={14} /></button></motion.div>}</AnimatePresence>
      <ConfirmationModal
        open={confirmation !== null}
        title={confirmation?.title ?? ""}
        message={confirmation?.message ?? ""}
        confirmLabel={confirmation?.confirmLabel ?? "Confirm"}
        busy={confirmationBusy}
        onCancel={() => setConfirmation(null)}
        onConfirm={runConfirmation}
      />
      {activeQuiz && <QuizInterface attempt={activeQuiz} onSubmit={submitQuiz} onClose={() => setActiveQuiz(null)} />}
    </main>
  );
}

function MarkdownContent({ content }: { content: string }) {
  return <div className="markdown-content"><ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown></div>;
}

function AuthScreen({ mode, setMode, onSubmit, error, busy }: {
  mode: "login" | "signup";
  setMode: (mode: "login" | "signup") => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  error: string;
  busy: boolean;
}) {
  return <main className="auth-screen"><div className="auth-decoration deco-a" /><div className="auth-decoration deco-b" /><div className="auth-brand"><div className="brand-mark"><GraduationCap size={19} /></div><span>study<span className="brand-accent">space</span></span></div><section className="auth-card"><div className="auth-emblem"><Sparkles size={20} /></div><span className="eyebrow">YOUR LEARNING, TOGETHER</span><h1>{mode === "login" ? "Welcome back" : "Find your focus"}</h1><p>{mode === "login" ? "Pick up where your curiosity left off." : "Create an account and start learning together."}</p><form onSubmit={onSubmit} className="auth-form">{mode === "signup" && <label>Your name<input name="name" autoComplete="name" placeholder="Alex Morgan" required minLength={1} maxLength={80} /></label>}<label>Email address<input name="email" type="email" autoComplete="email" placeholder="you@example.com" required /></label><label>Password<input name="password" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} placeholder="At least 8 characters" required minLength={8} maxLength={128} /></label>{error && <div className="form-error">{error}</div>}<button className="button-primary auth-submit" type="submit" disabled={busy}>{busy ? <LoaderCircle className="spin" size={17} /> : mode === "login" ? "Sign in to Studyspace" : "Create your account"} {!busy && <span>→</span>}</button></form><div className="auth-switch">{mode === "login" ? "New to Studyspace?" : "Already have an account?"}<button onClick={() => setMode(mode === "login" ? "signup" : "login")}>{mode === "login" ? "Create an account" : "Sign in"}</button></div><div className="auth-foot"><span><Check size={12} /> Private study rooms</span><span><Check size={12} /> Built for curious minds</span></div></section><span className="auth-caption">A little progress each day adds up to big results.</span></main>;
}
