import { LlmUsageStage, Prisma } from "@prisma/client";
import { prisma } from "../db";

const routingStages: LlmUsageStage[] = [LlmUsageStage.router, LlmUsageStage.fallback, LlmUsageStage.query_rewriter];
const generationStages: LlmUsageStage[] = [LlmUsageStage.answer, LlmUsageStage.grader, LlmUsageStage.quiz_gen, LlmUsageStage.repair];

const numeric = (value: unknown): number => {
  if (value === null || value === undefined) return 0;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
};

function usageTotals(
  row: {
    _count: { _all: number };
    _sum: {
      inputTokens: number | null;
      outputTokens: number | null;
      cachedTokens: number | null;
      reasoningTokens: number | null;
      estimatedCostUsd: Prisma.Decimal | null;
    };
  },
) {
  return {
    calls: row._count._all,
    inputTokens: numeric(row._sum.inputTokens),
    outputTokens: numeric(row._sum.outputTokens),
    cachedTokens: numeric(row._sum.cachedTokens),
    reasoningTokens: numeric(row._sum.reasoningTokens),
    estimatedUsd: numeric(row._sum.estimatedCostUsd),
  };
}

const sumSelection = {
  inputTokens: true,
  outputTokens: true,
  cachedTokens: true,
  reasoningTokens: true,
  estimatedCostUsd: true,
} as const;

export async function getUsageSummary() {
  const [all, routing, generation, stageRows, modelRows] = await Promise.all([
    prisma.llmUsageEvent.aggregate({ _count: { _all: true }, _sum: sumSelection }),
    prisma.llmUsageEvent.aggregate({
      where: { stage: { in: routingStages } }, _count: { _all: true }, _sum: sumSelection,
    }),
    prisma.llmUsageEvent.aggregate({
      where: { stage: { in: generationStages } }, _count: { _all: true }, _sum: sumSelection,
    }),
    prisma.llmUsageEvent.groupBy({
      by: ["stage"], _count: { _all: true }, _sum: sumSelection,
      orderBy: { stage: "asc" },
    }),
    prisma.llmUsageEvent.groupBy({
      by: ["provider", "model", "pricingVersion"], _count: { _all: true }, _sum: sumSelection,
      orderBy: [{ provider: "asc" }, { model: "asc" }],
    }),
  ]);
  return {
    totals: usageTotals(all),
    routing: usageTotals(routing),
    generation: usageTotals(generation),
    stageBreakdown: stageRows.map((row) => ({ stage: row.stage, ...usageTotals(row) })),
    modelBreakdown: modelRows.map((row) => ({
      provider: row.provider,
      model: row.model,
      pricingVersion: row.pricingVersion,
      ...usageTotals(row),
    })),
  };
}

export async function getRoomUsageRollups() {
  const rows = await prisma.llmUsageEvent.groupBy({
    by: ["roomId"], _count: { _all: true }, _sum: sumSelection,
    orderBy: { _sum: { estimatedCostUsd: "desc" } },
  });
  const rooms = await prisma.room.findMany({
    where: { id: { in: rows.map((row) => row.roomId) } },
    select: { id: true, name: true },
  });
  const names = new Map(rooms.map((room) => [room.id, room.name]));
  return rows.map((row) => ({ roomId: row.roomId, roomName: names.get(row.roomId) ?? "Deleted room", ...usageTotals(row) }));
}

export async function getRoomUsage(roomId: string) {
  const [totals, stageRows, modelRows] = await Promise.all([
    prisma.llmUsageEvent.aggregate({ where: { roomId }, _count: { _all: true }, _sum: sumSelection }),
    prisma.llmUsageEvent.groupBy({
      by: ["stage"], where: { roomId }, _count: { _all: true }, _sum: sumSelection,
      orderBy: { stage: "asc" },
    }),
    prisma.llmUsageEvent.groupBy({
      by: ["provider", "model", "pricingVersion"], where: { roomId },
      _count: { _all: true }, _sum: sumSelection,
      orderBy: [{ provider: "asc" }, { model: "asc" }],
    }),
  ]);
  return {
    roomId,
    totals: usageTotals(totals),
    stageBreakdown: stageRows.map((row) => ({ stage: row.stage, ...usageTotals(row) })),
    modelBreakdown: modelRows.map((row) => ({
      provider: row.provider, model: row.model, pricingVersion: row.pricingVersion, ...usageTotals(row),
    })),
  };
}
