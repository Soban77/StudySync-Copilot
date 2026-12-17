import { QuizAttemptStatus } from "@prisma/client";

export type QuizOfferAction = "accept" | "decline";

export function nextQuizOfferStatus(
  status: QuizAttemptStatus,
  action: QuizOfferAction,
): QuizAttemptStatus | null {
  if (status !== QuizAttemptStatus.OFFERED) return null;
  return action === "accept"
    ? QuizAttemptStatus.IN_PROGRESS
    : QuizAttemptStatus.DECLINED;
}

export function documentCoverageRatio(coveredPages: number, totalPages: number): number {
  if (!Number.isInteger(coveredPages) || !Number.isInteger(totalPages) || totalPages <= 0) {
    return 0;
  }
  return Math.min(1, Math.max(0, coveredPages) / totalPages);
}

export function shouldOfferCoverageQuiz(ratio: number, alreadyOffered: boolean): boolean {
  return ratio >= 0.75 && !alreadyOffered;
}
