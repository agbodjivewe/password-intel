/**
 * Appels à l'API FastAPI.
 *
 * Forme de la réponse de POST /analyze (contrat avec api/main.py) :
 * {
 *   predicted_label: "Faible" | "Moyen" | "Fort",
 *   predicted_class: 0 | 1 | 2,
 *   confidence: number,                     // 0..1
 *   probabilities: { Faible, Moyen, Fort }, // somme = 1
 *   score: number,                          // 0..100, pour la jauge
 *   log10_guesses_reference: number,
 *   features: { [nom]: number },            // les 45 caractéristiques
 *   feature_labels: { [nom]: string },      // libellés lisibles
 *   feature_groups: { [groupe]: string[] }, // regroupement par catégorie
 *   explanation: [{ feature, label, value, shap, direction }],
 *   base_value: number,
 *   recommendations: [{ severity, title, detail, gain }],
 *   model: string,
 *   disclaimer: string
 * }
 */

const BASE = import.meta.env.VITE_API_URL ?? "/api";

/** Analyse un mot de passe. La chaîne est transmise au backend local
 *  uniquement ; elle n'est ni stockée ni journalisée (cf. api/main.py). */
export async function analyze(password, signal) {
  const res = await fetch(`${BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password }),
    signal,
  });
  if (!res.ok) throw new Error(`API ${res.status}`);
  return res.json();
}

export async function fetchMetrics() {
  const res = await fetch(`${BASE}/metrics`);
  if (!res.ok) throw new Error(`API ${res.status}`);
  return res.json();
}
