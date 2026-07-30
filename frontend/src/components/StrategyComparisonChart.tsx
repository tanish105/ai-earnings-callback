interface Bar {
  label: string;
  value: number;
  color: string;
}

const WIDTH = 640;
const BAR_HEIGHT = 28;
const BAR_GAP = 16;
const PADDING_LEFT = 140;
const PADDING_RIGHT = 60;

export function StrategyComparisonChart({ bars }: { bars: Bar[] }) {
  const maxAbs = Math.max(...bars.map((b) => Math.abs(b.value)), 0.01);
  const plotWidth = WIDTH - PADDING_LEFT - PADDING_RIGHT;
  const height = bars.length * (BAR_HEIGHT + BAR_GAP) + BAR_GAP;
  const zeroX = PADDING_LEFT + plotWidth / 2;

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${height}`}
      role="img"
      aria-label="Cumulative return comparison across strategies"
      className="w-full"
    >
      <line
        x1={zeroX}
        y1={0}
        x2={zeroX}
        y2={height}
        stroke="currentColor"
        className="text-border"
        strokeWidth={1}
      />
      {bars.map((bar, idx) => {
        const y = BAR_GAP + idx * (BAR_HEIGHT + BAR_GAP);
        const barWidth = (Math.abs(bar.value) / maxAbs) * (plotWidth / 2 - 8);
        const x = bar.value >= 0 ? zeroX : zeroX - barWidth;
        const labelX = bar.value >= 0 ? zeroX + barWidth + 8 : zeroX - barWidth - 8;
        return (
          <g key={bar.label}>
            <text
              x={PADDING_LEFT - 12}
              y={y + BAR_HEIGHT / 2 + 4}
              textAnchor="end"
              className="fill-foreground text-xs font-medium"
            >
              {bar.label}
            </text>
            <rect x={x} y={y} width={Math.max(barWidth, 1)} height={BAR_HEIGHT} rx={4} fill={bar.color} />
            <text
              x={labelX}
              y={y + BAR_HEIGHT / 2 + 4}
              textAnchor={bar.value >= 0 ? "start" : "end"}
              className="fill-muted-foreground text-xs"
            >
              {bar.value >= 0 ? "+" : ""}
              {(bar.value * 100).toFixed(1)}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}
