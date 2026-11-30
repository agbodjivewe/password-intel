const COLORS = { Faible: "#f43f5e", Moyen: "#f59e0b", Fort: "#10b981" };

const C = 110, R = 92, START = 135, SWEEP = 270;

const polar = (deg, r) => [
  C + r * Math.cos((deg * Math.PI) / 180),
  C + r * Math.sin((deg * Math.PI) / 180),
];

function arc(from, to, r) {
  const [x1, y1] = polar(from, r);
  const [x2, y2] = polar(to, r);
  // large-arc-flag : sans lui, tout arc dépassant un demi-tour se dessine à l'envers
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${to - from > 180 ? 1 : 0} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

/** Jauge radiale animée : 0 = trivialement devinable,
 *  100 = aucune structure prévisible reconnue par le modèle. */
export default function Gauge({ score, label }) {
  const end = START + (SWEEP * score) / 100;
  const color = COLORS[label];

  return (
    <svg viewBox="0 0 220 200" className="gauge" role="img"
         aria-label={`Score de robustesse ${score.toFixed(0)} sur 100, classe ${label}`}>
      <defs>
        <linearGradient id="gaugeGrad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.55" />
          <stop offset="100%" stopColor={color} />
        </linearGradient>
        <filter id="gaugeGlow">
          <feGaussianBlur stdDeviation="4" result="b" />
          <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>

      <path d={arc(START, START + SWEEP, R)} fill="none"
            stroke="rgba(255,255,255,.07)" strokeWidth={13} strokeLinecap="round" />
      <path d={arc(START, Math.max(end, START + 0.6), R)} fill="none"
            stroke="url(#gaugeGrad)" strokeWidth={13} strokeLinecap="round"
            filter="url(#gaugeGlow)" className="gauge-arc" />

      {Array.from({ length: 28 }, (_, i) => {
        const a = START + (SWEEP * i) / 27;
        const [x1, y1] = polar(a, R - 18);
        const [x2, y2] = polar(a, R - 24);
        return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth={2}
                     strokeLinecap="round"
                     stroke={a <= end ? color : "rgba(255,255,255,.1)"} />;
      })}

      <text x={110} y={104} textAnchor="middle" className="g-val">{score.toFixed(0)}</text>
      <text x={110} y={128} textAnchor="middle" className="g-unit">/ 100</text>
      <text x={110} y={176} textAnchor="middle" className="g-lab" fill={color}>
        {label.toUpperCase()}
      </text>
    </svg>
  );
}
