export type Evaluation = { accuracy: number; precision: number; recall: number; f1_score: number; confusion_matrix: number[][] }
export type Model = { name: string; algorithm: string; version: string; trained_at: string; features: string[] }
export type Prediction = { prediction: number; label: string; failure_probability: number; model_version: string; request_id: string }
const base = import.meta.env.VITE_API_URL ?? ''
async function get<T>(path: string): Promise<T> { const r = await fetch(`${base}${path}`); if (!r.ok) throw new Error(`${r.status} ${r.statusText}`); return r.json() as Promise<T> }
export const api = {
  model: () => get<Model>('/api/v1/model'), evaluation: () => get<Evaluation>('/api/v1/model/evaluation'),
  versions: () => get<Array<Model & {stage: string}>>('/api/v1/model/versions'), history: () => get<Array<Prediction & {timestamp: string; input: Record<string, string | number>}>>('/api/v1/predictions/history?limit=12'),
  health: () => get<{status:string}>('/healthz'), ready: () => get<{status:string; model_version:string}>('/readyz'), telemetry: () => get<Array<{timestamp:string; latency_ms:number; status:number}>>('/api/v1/telemetry?limit=40'),
  predict: async (body: Record<string, string | number>) => { const r = await fetch(`${base}/api/v1/predictions`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) }); if (!r.ok) throw new Error((await r.json()).detail ?? 'Prediction failed'); return r.json() as Promise<Prediction> },
  batch: async (file: File) => { const fd = new FormData(); fd.append('file', file); const r = await fetch(`${base}/api/v1/predictions/batch`, {method:'POST', body:fd}); if (!r.ok) throw new Error((await r.json()).detail ?? 'Batch failed'); return r.json() as Promise<{total:number; predictions:Prediction[]}> }
}
