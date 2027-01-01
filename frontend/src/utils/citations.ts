import type {
  AnswerCitationResponse,
  RetrievalHitResponse,
} from "../types/api";

export type CitationSegment =
  | { kind: "text"; text: string }
  | { kind: "citation"; label: string; rawText: string };

export interface HydratedCitation {
  citation: AnswerCitationResponse;
  matchedChunk: RetrievalHitResponse | null;
}

const BRACKET_SPAN_RE = /\[([^\[\]]+)\]/g;
const VALID_SOURCE_TOKEN_RE = /^[Ss]([1-9]\d*)$/;

function appendText(segments: CitationSegment[], text: string): void {
  if (!text) return;
  const last = segments[segments.length - 1];
  if (last && last.kind === "text") {
    last.text += text;
  } else {
    segments.push({ kind: "text", text });
  }
}

/**
 * Splits grounded answer text into plain text and clickable verified citation segments.
 *
 * Mirrors backend `answer_generation.py` inline citation syntax:
 * - Single labels: `[S1]`, `[S2]` (case-insensitive, normalized to `S#`)
 * - Multi-source groups: `[S1, S2]`, `[S1; S2]`
 *
 * Scientific notation (`[0, 1]`, `[Table S1]`, `[Fig. S1]`, `[S_max]`, `[s_t, a_t]`,
 * `[CLS]`) and any label absent from `verifiedLabels` remain plain text so no
 * unverified or fabricated citation can ever become clickable.
 */
export function parseAnswerCitations(
  answer: string,
  verifiedLabels: ReadonlySet<string>,
): CitationSegment[] {
  if (!answer) {
    return [];
  }

  const normalizedVerified = new Set<string>();
  for (const label of verifiedLabels) {
    normalizedVerified.add(label.trim().toUpperCase());
  }

  const segments: CitationSegment[] = [];
  let cursor = 0;

  for (const match of answer.matchAll(BRACKET_SPAN_RE)) {
    const fullMatch = match[0];
    const inner = match[1] ?? "";
    const matchStart = match.index ?? 0;

    if (matchStart > cursor) {
      appendText(segments, answer.slice(cursor, matchStart));
    }

    const rawTokens = inner.split(/[,;]/);
    const parsedTokens: Array<{ label: string; raw: string }> = [];
    let allValidSourceTokens = rawTokens.length > 0;

    for (const rawToken of rawTokens) {
      const trimmed = rawToken.trim();
      const tokenMatch = VALID_SOURCE_TOKEN_RE.exec(trimmed);
      if (!tokenMatch || !tokenMatch[1]) {
        allValidSourceTokens = false;
        break;
      }
      parsedTokens.push({
        label: `S${tokenMatch[1]}`,
        raw: trimmed,
      });
    }

    if (!allValidSourceTokens) {
      appendText(segments, fullMatch);
      cursor = matchStart + fullMatch.length;
      continue;
    }

    const anyVerified = parsedTokens.some((t) =>
      normalizedVerified.has(t.label),
    );
    if (!anyVerified) {
      appendText(segments, fullMatch);
      cursor = matchStart + fullMatch.length;
      continue;
    }

    parsedTokens.forEach((token, idx) => {
      if (idx > 0) {
        appendText(segments, " ");
      }
      if (normalizedVerified.has(token.label)) {
        segments.push({
          kind: "citation",
          label: token.label,
          rawText: `[${token.label}]`,
        });
      } else {
        appendText(segments, `[${token.raw}]`);
      }
    });

    cursor = matchStart + fullMatch.length;
  }

  if (cursor < answer.length) {
    appendText(segments, answer.slice(cursor));
  }

  return segments;
}

export function joinCitationsWithChunks(
  citations: readonly AnswerCitationResponse[],
  retrievedChunks: readonly RetrievalHitResponse[] | null,
): HydratedCitation[] {
  const chunkById = new Map<string, RetrievalHitResponse>();
  if (retrievedChunks) {
    for (const hit of retrievedChunks) {
      chunkById.set(hit.chunk_id, hit);
    }
  }

  return citations.map((citation) => ({
    citation,
    matchedChunk: chunkById.get(citation.chunk_id) ?? null,
  }));
}

export function buildCitedLabelMap(
  citations: readonly AnswerCitationResponse[],
): ReadonlyMap<string, string[]> {
  const map = new Map<string, string[]>();
  for (const cit of citations) {
    const existing = map.get(cit.chunk_id);
    if (existing) {
      if (!existing.includes(cit.source_label)) {
        existing.push(cit.source_label);
      }
    } else {
      map.set(cit.chunk_id, [cit.source_label]);
    }
  }
  return map;
}

export function formatPageSummary(
  pageStart: number,
  pageEnd: number,
  pageNumbers?: readonly number[],
): string {
  if (pageNumbers && pageNumbers.length > 0) {
    const uniqueSorted = [...new Set(pageNumbers)].sort((a, b) => a - b);
    if (uniqueSorted.length === 1) {
      return `p. ${uniqueSorted[0]}`;
    }
    const first = uniqueSorted[0]!;
    const last = uniqueSorted[uniqueSorted.length - 1]!;
    const isContiguous = last - first + 1 === uniqueSorted.length;
    if (isContiguous) {
      return `pp. ${first}–${last}`;
    }
    return `pp. ${uniqueSorted.join(", ")}`;
  }

  if (pageStart === pageEnd) {
    return `p. ${pageStart}`;
  }
  return `pp. ${pageStart}–${pageEnd}`;
}

export function formatScore(
  value: number | null | undefined,
  decimals = 3,
): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return value.toFixed(decimals);
}
