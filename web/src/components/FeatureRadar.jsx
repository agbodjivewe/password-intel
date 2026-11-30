import {
  PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer,
} from "recharts";

const clamp = (v) => Math.max(0, Math.min(1, v));

/** Dix dimensions normalisées : 1 = atout, 0 = faiblesse.
 *  ATTENTION : ces coefficients sont des choix de PRÉSENTATION, calibrés à
 *  l'œil. Ils n'interviennent dans aucune prédiction. À assumer en soutenance. */
export function radarData(f) {
  return [
    { axis: "Longueur",        v: clamp(f.length / 18) },
    { axis: "Diversité",       v: clamp(f.unique_ratio) },
    { axis: "Alphabet",        v: clamp(f.charset_size / 95) },
    { axis: "Entropie",        v: clamp(f.entropy_theoretical / 110) },
    { axis: "Classes",         v: clamp(f.n_char_classes / 4) },
    { axis: "Anti-répétition", v: clamp(1 - f.repetition_ratio - (f.repeated_block_len ? 0.3 : 0)) },
    { axis: "Anti-séquence",   v: clamp(1 - Math.max(f.max_alpha_sequence, f.max_digit_sequence, f.max_keyboard_run) / 7) },
    { axis: "Imprévisibilité", v: clamp(1 - 0.55 * f.dict_coverage_ratio - 0.2 * f.common_base_hit - 0.25 * Math.min(f.n_common_bases / 2, 1)) },
    { axis: "Symboles",        v: clamp(f.n_special / 3) },
    { axis: "Structure",       v: clamp(1 - 0.5 * f.ends_with_year - 0.3 * (f.digit_suffix_len > 0 ? 1 : 0)) },
  ];
}

export default function FeatureRadar({ features }) {
  return (
    <ResponsiveContainer width="100%" height={330}>
      <RadarChart data={radarData(features)} outerRadius="72%">
        <defs>
          <linearGradient id="radarGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#6366f1" stopOpacity={0.45} />
            <stop offset="100%" stopColor="#22d3ee" stopOpacity={0.25} />
          </linearGradient>
        </defs>
        <PolarGrid stroke="rgba(255,255,255,.07)" />
        <PolarAngleAxis dataKey="axis" tick={{ fill: "#8891a8", fontSize: 10 }} />
        <PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} />
        <Radar dataKey="v" stroke="#818cf8" strokeWidth={2} fill="url(#radarGrad)"
               isAnimationActive animationDuration={450} />
      </RadarChart>
    </ResponsiveContainer>
  );
}
