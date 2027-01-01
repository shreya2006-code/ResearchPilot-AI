import type { ReactNode } from "react";

export type StatusTone = "neutral" | "success" | "warning" | "error" | "accent";

export interface StatusBadgeProps {
  label: string;
  tone?: StatusTone;
  pulse?: boolean;
  title?: string;
  icon?: ReactNode;
  className?: string;
}

const TONE_CLASSES: Record<StatusTone, string> = {
  neutral: "border-slate-200 bg-slate-100 text-slate-700",
  success: "border-emerald-200 bg-emerald-50 text-emerald-800",
  warning: "border-amber-200 bg-amber-50 text-amber-800",
  error: "border-rose-200 bg-rose-50 text-rose-800",
  accent: "border-indigo-200 bg-indigo-50 text-indigo-700",
};

const DOT_CLASSES: Record<StatusTone, string> = {
  neutral: "bg-slate-400",
  success: "bg-emerald-500",
  warning: "bg-amber-500",
  error: "bg-rose-500",
  accent: "bg-indigo-600",
};

export function StatusBadge({
  label,
  tone = "neutral",
  pulse = false,
  title,
  icon,
  className = "",
}: StatusBadgeProps) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium tracking-tight ${TONE_CLASSES[tone]} ${className}`.trim()}
    >
      {icon ? (
        <span className="shrink-0" aria-hidden="true">
          {icon}
        </span>
      ) : (
        <span
          className={`h-1.5 w-1.5 shrink-0 rounded-full ${DOT_CLASSES[tone]} ${
            pulse ? "animate-pulse" : ""
          }`}
          aria-hidden="true"
        />
      )}
      <span>{label}</span>
    </span>
  );
}
