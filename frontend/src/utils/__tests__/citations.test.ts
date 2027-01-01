import { describe, expect, it } from "vitest";
import type {
  AnswerCitationResponse,
  RetrievalHitResponse,
} from "../../types/api";
import {
  buildCitedLabelMap,
  formatPageSummary,
  formatScore,
  joinCitationsWithChunks,
  parseAnswerCitations,
} from "../citations";

describe("parseAnswerCitations", () => {
  it("parses single citations, multi-source groups, and lowercase labels when verified", () => {
    const verified = new Set(["S1", "S2", "S3"]);
    const segments = parseAnswerCitations(
      "Transformers improve translation [S1] and scale efficiently [s2, S3] as confirmed [S1; S2].",
      verified,
    );

    const citationLabels = segments
      .filter((s) => s.kind === "citation")
      .map((s) => s.label);
    expect(citationLabels).toEqual(["S1", "S2", "S3", "S1", "S2"]);
  });

  it("leaves unverified citation labels as plain text and never fabricates clickable chips", () => {
    const verified = new Set(["S1"]);
    const segments = parseAnswerCitations(
      "Verified claim [S1], unverified [S99], and mixed [S1, S99].",
      verified,
    );

    const citationLabels = segments
      .filter((s) => s.kind === "citation")
      .map((s) => s.label);
    expect(citationLabels).toEqual(["S1", "S1"]);

    const fullText = segments
      .map((s) => (s.kind === "text" ? s.text : s.rawText))
      .join("");
    expect(fullText).toContain("[S99]");
  });

  it("preserves scientific, mathematical, and supplementary bracket notation as plain text", () => {
    const verified = new Set(["S1", "S2"]);
    const text =
      "Values in [0, 1] and [-1, 1] with states [s_t, a_t], [S_max], [CLS], [Na+], [S0], [Table S1], [Fig. S1], and [Supplementary Table S1] are supported [S1].";
    const segments = parseAnswerCitations(text, verified);

    const citations = segments.filter((s) => s.kind === "citation");
    expect(citations).toHaveLength(1);
    expect(citations[0]?.label).toBe("S1");

    const plainText = segments
      .filter((s) => s.kind === "text")
      .map((s) => s.text)
      .join("");
    expect(plainText).toContain("[0, 1]");
    expect(plainText).toContain("[s_t, a_t]");
    expect(plainText).toContain("[S_max]");
    expect(plainText).toContain("[Table S1]");
    expect(plainText).toContain("[Fig. S1]");
    expect(plainText).toContain("[Supplementary Table S1]");
    expect(plainText).toContain("[S0]");
  });
});

describe("citation-to-retrieval-hit joining and formatting helpers", () => {
  const citation1: AnswerCitationResponse = {
    source_label: "S1",
    document_id: "doc-1",
    chunk_id: "chunk-1",
    original_filename: "attention.pdf",
    chunk_index: 0,
    page_start: 2,
    page_end: 4,
    page_numbers: [2, 4],
    page_spans: [
      { document_page_id: "p2", page_number: 2, char_start: 0, char_end: 120 },
      { document_page_id: "p4", page_number: 4, char_start: 0, char_end: 80 },
    ],
    quote: "Self-attention connects all positions.",
  };

  const hit1: RetrievalHitResponse = {
    rank: 1,
    chunk_id: "chunk-1",
    document_id: "doc-1",
    original_filename: "attention.pdf",
    chunk_index: 0,
    content: "Self-attention connects all positions with O(1) operations.",
    token_count: 14,
    page_start: 2,
    page_end: 4,
    page_spans: citation1.page_spans,
    rrf_score: 0.0327,
    semantic_rank: 1,
    semantic_score: 0.912,
    bm25_rank: 2,
    bm25_score: 4.56,
    rerank_rank: 1,
    rerank_score: 7.42,
  };

  it("joins citations with matching retrieval hits by chunk_id and handles null retrieved_chunks", () => {
    const joined = joinCitationsWithChunks([citation1], [hit1]);
    expect(joined).toHaveLength(1);
    expect(joined[0]?.matchedChunk?.rank).toBe(1);
    expect(joined[0]?.matchedChunk?.rerank_score).toBe(7.42);

    const withoutChunks = joinCitationsWithChunks([citation1], null);
    expect(withoutChunks).toHaveLength(1);
    expect(withoutChunks[0]?.matchedChunk).toBeNull();

    const labelMap = buildCitedLabelMap([citation1]);
    expect(labelMap.get("chunk-1")).toEqual(["S1"]);
  });

  it("formats contiguous, single, and non-contiguous (blank-skipped) page summaries and scores", () => {
    expect(formatPageSummary(3, 3, [3])).toBe("p. 3");
    expect(formatPageSummary(3, 5, [3, 4, 5])).toBe("pp. 3–5");
    expect(formatPageSummary(2, 4, [2, 4])).toBe("pp. 2, 4");
    expect(formatPageSummary(1, 2)).toBe("pp. 1–2");

    expect(formatScore(0.91234)).toBe("0.912");
    expect(formatScore(null)).toBe("—");
    expect(formatScore(Number.NaN)).toBe("—");
  });
});
