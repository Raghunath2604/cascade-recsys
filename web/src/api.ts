import type {
  AllReportsPayload,
  BanditOverview,
  BanditStats,
  ColdItemsResponse,
  CompareResponse,
  FeedbackResponse,
  HealthResponse,
  MetricsSnapshot,
  OverviewPayload,
  RecommendResponse,
  UserContext,
} from './types';

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`${res.status} ${res.statusText}${body ? `: ${body.slice(0, 160)}` : ''}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  overview: () => request<OverviewPayload>('/api/v1/overview'),
  reports: () => request<AllReportsPayload>('/api/v1/reports'),
  metricsSnapshot: () => request<MetricsSnapshot>('/api/v1/metrics/snapshot'),
  health: () => request<HealthResponse>('/health'),
  sampleUsers: (n = 40) => request<{ user_ids: number[] }>(`/sample_users?n=${n}`),
  userContext: (userId: number) => request<UserContext>(`/api/v1/user/${userId}/context`),
  recommend: (body: { user_id: number; k: number; explore: boolean; use_cache: boolean }) =>
    request<RecommendResponse>('/recommend', { method: 'POST', body: JSON.stringify(body) }),
  compare: (body: { user_id: number; k: number }) =>
    request<CompareResponse>('/api/v1/simulate/compare', { method: 'POST', body: JSON.stringify(body) }),
  feedback: (body: { user_id: number; item_id: number; clicked: boolean }) =>
    request<FeedbackResponse>('/feedback', { method: 'POST', body: JSON.stringify(body) }),
  banditItem: (itemId: number) => request<BanditStats>(`/bandit/${itemId}`),
  banditOverview: (limit = 20) => request<BanditOverview>(`/api/v1/bandit/overview?limit=${limit}`),
  coldItems: (limit = 16) => request<ColdItemsResponse>(`/api/v1/cold-items?limit=${limit}`),
  metricsText: async () => {
    const r = await fetch(`${BASE}/metrics`);
    if (!r.ok) throw new Error(`${r.status}`);
    return r.text();
  },
};
