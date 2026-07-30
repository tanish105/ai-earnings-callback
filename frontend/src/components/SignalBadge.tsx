const SIGNAL_STYLES: Record<string, string> = {
  bullish: "bg-emerald-600/15 text-emerald-700 dark:text-emerald-400 border-emerald-600/30",
  bearish: "bg-rose-600/15 text-rose-700 dark:text-rose-400 border-rose-600/30",
  neutral: "bg-muted text-muted-foreground border-border",
};

export function SignalBadge({ signal }: { signal: string | null | undefined }) {
  const key = (signal ?? "").toLowerCase();
  const className = SIGNAL_STYLES[key] ?? SIGNAL_STYLES.neutral;
  return (
    <span
      className={`inline-flex items-center rounded-full border px-3 py-1 text-sm font-semibold capitalize ${className}`}
    >
      {signal ?? "Unknown"}
    </span>
  );
}
