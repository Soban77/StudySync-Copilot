import { Router } from "express";
import { randomUUID } from "node:crypto";
import multer from "multer";
import path from "node:path";
import { RoomRole } from "@prisma/client";
import { config } from "../config";
import { prisma } from "../db";
import { HttpError } from "../middleware/errors";
import { requireAuth } from "../middleware/auth";
import { requireMembership } from "../services/rooms";
import { emitRoomEvent } from "../services/room-events";
import { persistIngestedDocument } from "../services/document-ingestion";
import { getDocumentIndexReadiness } from "../services/quizzes";

export const documentsRouter = Router({ mergeParams: true });
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024, files: 1 },
});

export function duplicateUploadConflict(input: {
  duplicateStatus?: string;
  allowDuplicate: boolean;
  similarFilename?: string | null;
  overlapRatio?: number;
}) {
  return input.duplicateStatus === "blocked" && !input.allowDuplicate
    ? {
        status: 409,
        body: {
          error: "A near-duplicate document is already indexed in this room.",
          similarDocumentId: null,
          similarFilename: input.similarFilename ?? null,
          overlapRatio: input.overlapRatio ?? 0,
          duplicateStatus: "blocked",
        },
      }
    : null;
}

export function uploadReadinessMetadata<T extends { id: string }>(document: T, chunkCount: number) {
  return { ...document, status: "ready" as const, chunkCount };
}

documentsRouter.post("/:roomId/documents", requireAuth, upload.single("file"), async (req, res, next) => {
  try {
    const membership = await requireMembership(req.user!.id, req.params.roomId);
    if (membership.role !== RoomRole.ADMIN) throw new HttpError(403, "Only room admins can upload course materials");
    if (!req.file) throw new HttpError(400, "A document file is required");
    const extension = path.extname(req.file.originalname).toLowerCase();
    const mimeType = extension === ".pdf" ? "application/pdf"
      : extension === ".txt" ? "text/plain"
        : extension === ".md" ? "text/markdown"
          : null;
    if (!mimeType) throw new HttpError(415, "Only PDF, TXT, and Markdown documents are supported");
    const filename = req.file.originalname.replace(/[\\/]/g, "_").slice(0, 255);
    const documentId = randomUUID();
    const allowDuplicate = req.body?.allowDuplicate === "true" || req.body?.allowDuplicate === true;

    const body = new FormData();
    body.append("room_id", req.params.roomId);
    body.append("document_id", documentId);
    body.append("allow_duplicate", String(allowDuplicate));
    body.append(
      "file",
      new Blob([Uint8Array.from(req.file.buffer)], { type: mimeType }),
      filename,
    );
    const response = await fetch(`${config.AI_SERVICE_URL}/ingest`, {
      method: "POST",
      headers: { "x-service-key": config.AI_SERVICE_API_KEY },
      body,
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new HttpError(response.status, detail || "Document ingestion failed");
    }
    const ingestion = await response.json() as {
      duplicate_status?: "none" | "warning" | "blocked";
      similar_document_id?: string | null;
      similar_filename?: string | null;
      overlap_ratio?: number;
      chunks?: number;
    };
    const duplicateMetadata = {
      similarDocumentId: ingestion.similar_document_id ?? null,
      similarFilename: ingestion.similar_filename ?? null,
      overlapRatio: ingestion.overlap_ratio ?? 0,
      duplicateStatus: ingestion.duplicate_status ?? "none",
    };
    const conflict = duplicateUploadConflict({
      duplicateStatus: duplicateMetadata.duplicateStatus,
      allowDuplicate,
      similarFilename: duplicateMetadata.similarFilename,
      overlapRatio: duplicateMetadata.overlapRatio,
    });
    if (conflict) {
      res.status(conflict.status).json({ ...conflict.body, similarDocumentId: duplicateMetadata.similarDocumentId });
      return;
    }
    const document = await persistIngestedDocument({
      roomId: req.params.roomId,
      documentId,
      persist: () => prisma.document.create({
        data: {
          id: documentId,
          roomId: req.params.roomId,
          filename,
          mimeType,
          content: Uint8Array.from(req.file!.buffer),
          uploadedBy: req.user!.id,
        },
        select: { id: true, filename: true, mimeType: true, createdAt: true },
      }),
      deleteVectors: async (roomId, orphanDocumentId) => {
        const cleanup = await fetch(`${config.AI_SERVICE_URL}/delete-document`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-service-key": config.AI_SERVICE_API_KEY,
          },
          body: JSON.stringify({ room_id: roomId, document_id: orphanDocumentId }),
        });
        if (!cleanup.ok) {
          const detail = await cleanup.text();
          throw new Error(`AI-service cleanup failed (${cleanup.status}): ${detail || cleanup.statusText}`);
        }
      },
    });
    const readyDocument = uploadReadinessMetadata(document, ingestion.chunks ?? 0);
    emitRoomEvent(req.params.roomId, "document-added", readyDocument);
    res.status(201).json({ ...readyDocument, ...duplicateMetadata });
  } catch (error) {
    next(error);
  }
});

documentsRouter.get("/:roomId/documents/:documentId/status", requireAuth, async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    const document = await prisma.document.findFirst({
      where: { id: req.params.documentId, roomId: req.params.roomId },
      select: { id: true },
    });
    if (!document) throw new HttpError(404, "Document not found in this room");
    res.json(await getDocumentIndexReadiness(req.params.roomId, document.id));
  } catch (error) {
    next(error);
  }
});

documentsRouter.delete("/:roomId/documents/:documentId", requireAuth, async (req, res, next) => {
  try {
    const membership = await requireMembership(req.user!.id, req.params.roomId);
    if (membership.role !== RoomRole.ADMIN) throw new HttpError(403, "Only room admins can delete course materials");
    const document = await prisma.document.findFirst({
      where: { id: req.params.documentId, roomId: req.params.roomId },
      select: { id: true },
    });
    if (!document) throw new HttpError(404, "Document not found");

    const response = await fetch(`${config.AI_SERVICE_URL}/delete-document`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-service-key": config.AI_SERVICE_API_KEY },
      body: JSON.stringify({ room_id: req.params.roomId, document_id: document.id }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new HttpError(response.status || 502, detail || "Document vectors could not be removed");
    }
    await prisma.document.delete({ where: { id: document.id } });
    emitRoomEvent(req.params.roomId, "document-deleted", { documentId: document.id });
    res.status(204).end();
  } catch (error) {
    next(error);
  }
});

documentsRouter.get("/:roomId/documents/:documentId/content", requireAuth, async (req, res, next) => {
  try {
    await requireMembership(req.user!.id, req.params.roomId);
    const document = await prisma.document.findFirst({
      where: { id: req.params.documentId, roomId: req.params.roomId },
      select: { filename: true, mimeType: true, content: true },
    });
    if (!document) throw new HttpError(404, "Document not found");
    res.setHeader("Content-Type", document.mimeType);
    res.setHeader("Content-Disposition", `inline; filename*=UTF-8''${encodeURIComponent(document.filename)}`);
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.send(Buffer.from(document.content));
  } catch (error) {
    next(error);
  }
});
