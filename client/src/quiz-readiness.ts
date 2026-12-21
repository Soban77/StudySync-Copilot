export type DocumentIndexStatus = "indexing" | "ready" | "failed";

export function canChooseDocumentQuizDifficulty(
  status: DocumentIndexStatus | undefined,
  chunkCount: number | undefined,
): boolean {
  return status === "ready" && Number.isFinite(chunkCount) && (chunkCount ?? 0) > 0;
}

export function quizReadinessFromConflict(status: number, reportedStatus?: DocumentIndexStatus): DocumentIndexStatus | null {
  if (status !== 409) return null;
  return reportedStatus ?? "indexing";
}
