import type { ReasonCard } from "@/lib/eventTypes";

const DIRECTION_STYLES: Record<ReasonCard["direction"], string> = {
  supports_bullish: "border-l-emerald-600",
  supports_bearish: "border-l-rose-600",
  mixed: "border-l-border",
};

const DIRECTION_LABELS: Record<ReasonCard["direction"], string> = {
  supports_bullish: "Leans bullish",
  supports_bearish: "Leans bearish",
  mixed: "Mixed",
};

const STRENGTH_LABELS: Record<ReasonCard["strength"], string> = {
  weak: "Weak signal",
  moderate: "Moderate signal",
  strong: "Strong signal",
};

function formatTheme(theme: string): string {
  return theme.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function ReasonCardView({ card }: { card: ReasonCard }) {
  return (
    <div
      className={`flex flex-col gap-3 rounded-lg border border-border border-l-4 bg-background p-5 shadow-sm ${DIRECTION_STYLES[card.direction]}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold">{formatTheme(card.theme)}</h3>
        <div className="flex gap-2 text-xs text-muted-foreground">
          <span>{DIRECTION_LABELS[card.direction]}</span>
          <span aria-hidden>·</span>
          <span>{STRENGTH_LABELS[card.strength]}</span>
        </div>
      </div>
      <p className="text-sm">{card.plain_language}</p>
      {card.matched_keywords.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {card.matched_keywords.map((keyword) => (
            <span
              key={keyword}
              className="rounded-full bg-muted px-2 py-0.5 text-xs text-muted-foreground"
            >
              {keyword}
            </span>
          ))}
        </div>
      )}
      {card.evidence_excerpts.length > 0 && (
        <ul className="flex flex-col gap-2 border-t border-border pt-3">
          {card.evidence_excerpts.map((excerpt, idx) => (
            <li key={idx} className="text-sm">
              <span className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
                {formatTheme(excerpt.section_type)} · {excerpt.sentiment_label}
              </span>
              <p className="mt-1 border-l-2 border-border pl-3 text-muted-foreground italic">
                &ldquo;{excerpt.text}&rdquo;
              </p>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
