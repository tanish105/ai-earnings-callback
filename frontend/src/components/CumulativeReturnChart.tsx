import type { PeriodReturn } from "@/lib/backtestTypes";

const WIDTH = 640;
const HEIGHT = 220;
const PADDING = 32;

function buildEquityCurve(periodReturns: PeriodReturn[]): number[] {
  let equity = 1;
  const curve = [1];
  for (const period of periodReturns) {
    equity *= 1 + period.period_return;
    curve.push(equity);
  }
  return curve;
}

export function CumulativeReturnChart({ periodReturns }: { periodReturns: PeriodReturn[] }) {
  if (periodReturns.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">
        Not enough completed trades yet to plot a cumulative return curve.
      </p>
    );
  }

  const curve = buildEquityCurve(periodReturns);
  const min = Math.min(...curve);
  const max = Math.max(...curve);
  const range = max - min || 1;

  const plotWidth = WIDTH - PADDING * 2;
  const plotHeight = HEIGHT - PADDING * 2;

  const points = curve.map((value, idx) => {
    const x = PADDING + (idx / (curve.length - 1 || 1)) * plotWidth;
    const y = PADDING + plotHeight - ((value - min) / range) * plotHeight;
    return { x, y };
  });

  const path = points.map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
  const baselineY = PADDING + plotHeight - ((1 - min) / range) * plotHeight;
  const finalValue = curve[curve.length - 1];
  const finalReturn = (finalValue - 1) * 100;
  const isPositive = finalReturn >= 0;
  const lineColor = isPositive ? "#059669" : "#e11d48";

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      role="img"
      aria-label={`Cumulative return curve ending at ${finalReturn.toFixed(1)} percent`}
      className="w-full"
    >
      <line
        x1={PADDING}
        y1={baselineY}
        x2={WIDTH - PADDING}
        y2={baselineY}
        stroke="currentColor"
        className="text-border"
        strokeWidth={1}
        strokeDasharray="4 4"
      />
      <path d={path} fill="none" stroke={lineColor} strokeWidth={2} strokeLinecap="round" />
      <circle cx={points[points.length - 1].x} cy={points[points.length - 1].y} r={4} fill={lineColor} />
      <text
        x={points[points.length - 1].x}
        y={points[points.length - 1].y - 10}
        textAnchor="end"
        className="fill-foreground text-xs font-semibold"
      >
        {isPositive ? "+" : ""}
        {finalReturn.toFixed(1)}%
      </text>
      <text x={PADDING} y={HEIGHT - 6} className="fill-muted-foreground text-[10px]">
        First trade
      </text>
      <text x={WIDTH - PADDING} y={HEIGHT - 6} textAnchor="end" className="fill-muted-foreground text-[10px]">
        Most recent
      </text>
    </svg>
  );
}
