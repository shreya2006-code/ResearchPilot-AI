import { useMemo } from "react";
import type { AnswerCitationResponse } from "../../types/api";
import { parseAnswerCitations } from "../../utils/citations";

export interface CitationTextProps {
  answer: string;
  citations: readonly AnswerCitationResponse[];
  activeCitationLabel?: string | null;
  onSelectCitation: (sourceLabel: string) => void;
}

export function CitationText({
  answer,
  citations,
  activeCitationLabel = null,
  onSelectCitation,
}: CitationTextProps) {
  const segments = useMemo(() => {
    const verifiedLabels = new Set(
      citations.map((cit) => cit.source_label.trim().toUpperCase()),
    );
    return parseAnswerCitations(answer, verifiedLabels);
  }, [answer, citations]);

  const normalizedActive = activeCitationLabel?.trim().toUpperCase() ?? null;

  return (
    <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
      {segments.map((segment, index) => {
        if (segment.kind === "text") {
          return <span key={`text-${index}`}>{segment.text}</span>;
        }

        const isActive = normalizedActive === segment.label;
        return (
          <button
            key={`cit-${segment.label}-${index}`}
            type="button"
            onClick={() => onSelectCitation(segment.label)}
            aria-label={`Inspect citation ${segment.label}`}
            aria-pressed={isActive}
            className={`mx-0.5 inline-flex items-center rounded border px-1.5 py-0.5 align-baseline font-mono text-[11px] font-semibold leading-none transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:outline-none ${
              isActive
                ? "border-indigo-600 bg-indigo-600 text-white"
                : "border-indigo-200 bg-indigo-50 text-indigo-700 hover:border-indigo-300 hover:bg-indigo-100"
            }`}
          >
            {segment.rawText}
          </button>
        );
      })}
    </div>
  );
}
