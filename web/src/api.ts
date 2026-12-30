import { sampleBeta } from './math';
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
  SlateItem,
  UserContext,
} from './types';

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';

interface SnapshotItem {
  item_id: number;
  category_id: number;
  is_cold: boolean;
  score: number;
}

interface SnapshotUser {
  context: UserContext;
  seen_excluded: number;
  popularity: SnapshotItem[];
  two_tower: SnapshotItem[];
  ranked_pool: SnapshotItem[];
}

interface SnapshotData {
  mode: 'snapshot';
  model_version: string;
  health: HealthResponse;
  user_ids: number[];
  users: Record<string, SnapshotUser>;
  cold_threshold: number;
  total_cold_items: number;
  cold_items: {
    item_id: number;
    category_id: number;
    pre_cutoff_events: number;
    price_tier: number;
    is_cold: boolean;
  }[];
  bandit_prior: {
    alpha0: number;
    beta0: number;
    kappa: number;
    cat_shrinkage: number;
    min_impressions: number;
    n_explore: number;
    explore_positions: number[];
  };
  ref_timings: {
    inproc_uncached_ms: Record<string, number> | null;
    inproc_cached_ms: number | null;
    http_uncached_p50_ms: number | null;
  };
}

interface LocalBanditState {
  imp: Record<string, number>;
  clk: Record<string, number>;
  catImp: Record<string, number>;
  catClk: Record<string, number>;
  globImp: number;
  globClk: number;
  requests: number;
  cacheHits: number;
  cacheMisses: number;
  exploreSlots: number;
  feedbackEvents: number;
  cachedUsers: string[];
  latencies: number[];
}

const BANDIT_STORAGE_KEY = 'cascade_recsys_snapshot_bandit_v1';
const BUCKETS_MS = [5, 10, 20, 30, 50, 100, 250, 500, 1000];

function defaultState(): LocalBanditState {
  return {
    imp: {},
    clk: {},
    catImp: {},
    catClk: {},
    globImp: 0,
    globClk: 0,
    requests: 0,
    cacheHits: 0,
    cacheMisses: 0,
    exploreSlots: 0,
    feedbackEvents: 0,
    cachedUsers: [],
    latencies: [],
  };
}

function loadBandit(): LocalBanditState {
  try {
    const raw = localStorage.getItem(BANDIT_STORAGE_KEY);
    if (raw) return { ...defaultState(), ...(JSON.parse(raw) as Partial<LocalBanditState>) };
  } catch {
    // ignore storage errors
  }
  return defaultState();
}

function saveBandit(st: LocalBanditState): void {
  try {
    localStorage.setItem(BANDIT_STORAGE_KEY, JSON.stringify(st));
  } catch {
    // ignore storage errors
  }
}

let activeMode: 'unknown' | 'live' | 'snapshot' = BASE ? 'live' : 'unknown';
let cachedSnapshot: SnapshotData | null = null;
let cachedReports: AllReportsPayload | null = null;
let memBandit: LocalBanditState | null = null;

function isLocalhost(): boolean {
  const h = window.location.hostname;
  return h === 'localhost' || h === '127.0.0.1';
}

export function getApiMode(): 'live' | 'snapshot' | 'unknown' {
  return activeMode;
}

async function ensureSnapshot(): Promise<{ snap: SnapshotData; reports: AllReportsPayload }> {
  if (!cachedSnapshot || !cachedReports) {
    const [sRes, rRes] = await Promise.all([fetch('/data/snapshot.json'), fetch('/data/reports.json')]);
    if (!sRes.ok || !rRes.ok) {
      throw new Error(`Snapshot assets unavailable (${sRes.status}/${rRes.status})`);
    }
    cachedSnapshot = (await sRes.json()) as SnapshotData;
    cachedReports = (await rRes.json()) as AllReportsPayload;
  }
  if (!memBandit) memBandit = loadBandit();
  return { snap: cachedSnapshot, reports: cachedReports };
}

function getPosterior(snap: SnapshotData, st: LocalBanditState, itemId: number, catId: number): { a: number; b: number; imp: number; clk: number; mean: number } {
  const { alpha0, beta0, kappa, cat_shrinkage } = snap.bandit_prior;
  const g = (st.globClk + alpha0) / (st.globImp + alpha0 + beta0);
  const ci = st.catImp[String(catId)] || 0;
  const cc = st.catClk[String(catId)] || 0;
  const m = catId >= 0 ? (cc + cat_shrinkage * g) / (ci + cat_shrinkage) : g;
  const imp = st.imp[String(itemId)] || 0;
  const rawClk = st.clk[String(itemId)] || 0;
  const clk = imp > 0 ? Math.min(rawClk, imp) : rawClk;
  const a = kappa * m + clk;
  const b = kappa * (1 - m) + Math.max(imp - clk, 0);
  return { a, b, imp, clk, mean: a / (a + b) };
}

function composeSnapshotSlate(
  snap: SnapshotData,
  st: LocalBanditState,
  pool: SnapshotItem[],
  k: number,
  explore: boolean,
): SlateItem[] {
  const { n_explore, explore_positions, min_impressions } = snap.bandit_prior;
  const nExp = explore ? Math.min(n_explore, Math.max(k - 1, 0)) : 0;
  const chosen: { item: SnapshotItem; theta: number }[] = [];
  if (nExp > 0) {
    const lo = k - nExp;
    const candidates = pool
      .slice(lo)
      .filter((it) => it.is_cold || (st.imp[String(it.item_id)] || 0) < min_impressions);
    if (candidates.length > 0) {
      const scored = candidates.map((it) => {
        const p = getPosterior(snap, st, it.item_id, it.category_id);
        return { item: it, theta: sampleBeta(p.a, p.b) };
      });
      scored.sort((x, y) => y.theta - x.theta);
      chosen.push(...scored.slice(0, nExp));
    }
  }
  const chosenIds = new Set(chosen.map((c) => c.item.item_id));
  const rest = pool.filter((it) => !chosenIds.has(it.item_id));
  const free = explore_positions.filter((p) => p < k).slice(0, chosen.length);
  for (let p = k - 1; p >= 0 && free.length < chosen.length; p--) {
    if (!free.includes(p)) free.push(p);
  }
  free.sort((a, b) => a - b);
  const slate: (SlateItem | null)[] = Array(k).fill(null);
  chosen.forEach((c, idx) => {
    const pos = free[idx];
    slate[pos] = {
      item_id: c.item.item_id,
      position: pos,
      source: 'explore',
      score: c.item.score,
      category_id: c.item.category_id,
      is_cold: c.item.is_cold,
      theta: c.theta,
    };
  });
  let rIdx = 0;
  for (let pos = 0; pos < k; pos++) {
    if (slate[pos] === null && rIdx < rest.length) {
      const it = rest[rIdx++];
      slate[pos] = {
        item_id: it.item_id,
        position: pos,
        source: 'exploit',
        score: it.score,
        category_id: it.category_id,
        is_cold: it.is_cold,
        theta: null,
      };
    }
  }
  return slate.filter((s): s is SlateItem => s !== null);
}

function buildMetricsSnapshot(snap: SnapshotData, st: LocalBanditState): MetricsSnapshot {
  const arr = [...st.latencies].sort((a, b) => a - b);
  const pct = (q: number) => (arr.length ? arr[Math.min(arr.length - 1, Math.floor((q / 100) * arr.length))] : 0);
  const histogram = BUCKETS_MS.map((b) => ({ le: String(b), count: arr.filter((v) => v <= b).length }));
  histogram.push({ le: '+Inf', count: arr.length });
  const totalHitMiss = st.cacheHits + st.cacheMisses;
  return {
    counters: {
      requests: st.requests,
      cache_hits: st.cacheHits,
      cache_misses: st.cacheMisses,
      explore_slots_served: st.exploreSlots,
      feedback_events: st.feedbackEvents,
      clicks: st.globClk,
      fallbacks: 0,
    },
    cache_hit_ratio: totalHitMiss > 0 ? st.cacheHits / totalHitMiss : 0,
    explore_slots_per_req: st.requests > 0 ? st.exploreSlots / st.requests : 0,
    latency_p50_ms: pct(50),
    latency_p95_ms: pct(95),
    latency_p99_ms: pct(99),
    latency_mean_ms: arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0,
    latency_count: arr.length,
    latency_sum_ms: arr.reduce((a, b) => a + b, 0),
    histogram,
    health: snap.health,
  };
}

function findCategory(snap: SnapshotData, itemId: number): number {
  for (const c of snap.cold_items) {
    if (c.item_id === itemId) return c.category_id;
  }
  for (const u of Object.values(snap.users)) {
    for (const arr of [u.ranked_pool, u.two_tower, u.popularity]) {
      const m = arr.find((it) => it.item_id === itemId);
      if (m) return m.category_id;
    }
  }
  return -1;
}

async function liveRequest<T>(path: string, init?: RequestInit): Promise<T> {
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

async function resolveMode(): Promise<'live' | 'snapshot'> {
  if (activeMode === 'live' || activeMode === 'snapshot') return activeMode;
  if (!isLocalhost()) {
    // Public static hosting (e.g. Vercel without VITE_API_BASE_URL): avoid failing 404 probe calls.
    activeMode = 'snapshot';
    return 'snapshot';
  }
  try {
    const r = await fetch('/health', { signal: AbortSignal.timeout(1500) });
    if (r.ok) {
      const ct = r.headers.get('content-type') || '';
      if (ct.includes('application/json')) {
        activeMode = 'live';
        return 'live';
      }
    }
  } catch {
    // fall through to snapshot
  }
  activeMode = 'snapshot';
  return 'snapshot';
}

export const api = {
  overview: async (): Promise<OverviewPayload> => {
    if ((await resolveMode()) === 'live') return liveRequest<OverviewPayload>('/api/v1/overview');
    const { snap, reports } = await ensureSnapshot();
    return {
      health: snap.health,
      metrics: buildMetricsSnapshot(snap, memBandit!),
      ...reports,
    };
  },

  reports: async (): Promise<AllReportsPayload> => {
    if ((await resolveMode()) === 'live') return liveRequest<AllReportsPayload>('/api/v1/reports');
    return (await ensureSnapshot()).reports;
  },

  metricsSnapshot: async (): Promise<MetricsSnapshot> => {
    if ((await resolveMode()) === 'live') return liveRequest<MetricsSnapshot>('/api/v1/metrics/snapshot');
    const { snap } = await ensureSnapshot();
    return buildMetricsSnapshot(snap, memBandit!);
  },

  health: async (): Promise<HealthResponse> => {
    if ((await resolveMode()) === 'live') return liveRequest<HealthResponse>('/health');
    return (await ensureSnapshot()).snap.health;
  },

  sampleUsers: async (n = 40): Promise<{ user_ids: number[] }> => {
    if ((await resolveMode()) === 'live') return liveRequest<{ user_ids: number[] }>(`/sample_users?n=${n}`);
    return { user_ids: (await ensureSnapshot()).snap.user_ids.slice(0, n) };
  },

  userContext: async (userId: number): Promise<UserContext> => {
    if ((await resolveMode()) === 'live') return liveRequest<UserContext>(`/api/v1/user/${userId}/context`);
    const { snap } = await ensureSnapshot();
    const u = snap.users[String(userId)];
    if (u) return u.context;
    return { user_id: userId, has_history: false, n_events: 0, n_seen: 0, history: [] };
  },

  recommend: async (body: {
    user_id: number;
    k: number;
    explore: boolean;
    use_cache: boolean;
  }): Promise<RecommendResponse> => {
    if ((await resolveMode()) === 'live') {
      return liveRequest<RecommendResponse>('/recommend', { method: 'POST', body: JSON.stringify(body) });
    }
    const { snap } = await ensureSnapshot();
    const st = memBandit!;
    const uKey = String(body.user_id);
    const u = snap.users[uKey];
    const cacheHit = Boolean(body.use_cache && u && st.cachedUsers.includes(uKey));
    const pool = u ? u.ranked_pool : Object.values(snap.users)[0]?.popularity || [];
    const source = u ? 'two_stage' : 'popularity_cold_user';
    const items = composeSnapshotSlate(snap, st, pool, body.k, body.explore);

    if (body.use_cache && u && !st.cachedUsers.includes(uKey)) {
      st.cachedUsers.push(uKey);
    }
    for (const it of items) {
      st.imp[String(it.item_id)] = (st.imp[String(it.item_id)] || 0) + 1;
      st.catImp[String(it.category_id)] = (st.catImp[String(it.category_id)] || 0) + 1;
      st.globImp += 1;
      if (it.source === 'explore') st.exploreSlots += 1;
    }
    st.requests += 1;
    if (cacheHit) st.cacheHits += 1;
    else st.cacheMisses += 1;

    // Report real reference timings from the verified RetailRocket in-process benchmark
    const ref = snap.ref_timings.inproc_uncached_ms;
    const timings: Record<string, number> = cacheHit
      ? {
          cache_ms: 0.12,
          bandit_ms: Number((ref?.bandit_ms ?? 1.11).toFixed(2)),
          total_ms: Number(((snap.ref_timings.inproc_cached_ms ?? 0.95) + 0.1).toFixed(2)),
        }
      : {
          cache_ms: body.use_cache ? 0.15 : 0,
          retrieval_ms: Number((ref?.retrieval_ms ?? 7.93).toFixed(2)),
          rank_ms: Number((ref?.rank_ms ?? 3.37).toFixed(2)),
          bandit_ms: Number((ref?.bandit_ms ?? 1.11).toFixed(2)),
          total_ms: Number(((ref?.retrieval_ms ?? 7.93) + (ref?.rank_ms ?? 3.37) + (ref?.bandit_ms ?? 1.11)).toFixed(2)),
        };
    st.latencies.push(timings.total_ms);
    if (st.latencies.length > 500) st.latencies.shift();
    saveBandit(st);

    return {
      user_id: body.user_id,
      items,
      cache_hit: cacheHit,
      source,
      timings_ms: timings,
      model_version: snap.model_version,
    };
  },

  compare: async (body: { user_id: number; k: number }): Promise<CompareResponse> => {
    if ((await resolveMode()) === 'live') {
      return liveRequest<CompareResponse>('/api/v1/simulate/compare', { method: 'POST', body: JSON.stringify(body) });
    }
    const { snap } = await ensureSnapshot();
    const st = memBandit!;
    const u = snap.users[String(body.user_id)] || Object.values(snap.users)[0];
    const fmt = (arr: SnapshotItem[]): SlateItem[] =>
      arr.slice(0, body.k).map((it, pos) => ({
        item_id: it.item_id,
        position: pos,
        source: 'exploit',
        score: it.score,
        category_id: it.category_id,
        is_cold: it.is_cold,
        theta: null,
      }));
    const ref = snap.ref_timings.inproc_uncached_ms;
    return {
      user_id: body.user_id,
      has_history: Boolean(snap.users[String(body.user_id)]),
      k: body.k,
      seen_excluded: u?.seen_excluded,
      policies: {
        popularity: { latency_ms: 0.1, items: fmt(u.popularity) },
        two_tower: { latency_ms: Number((ref?.retrieval_ms ?? 7.93).toFixed(1)), items: fmt(u.two_tower) },
        lightgbm: {
          latency_ms: Number(((ref?.retrieval_ms ?? 7.93) + (ref?.rank_ms ?? 3.37)).toFixed(1)),
          items: fmt(u.ranked_pool),
        },
        bandit: {
          latency_ms: Number(
            ((ref?.retrieval_ms ?? 7.93) + (ref?.rank_ms ?? 3.37) + (ref?.bandit_ms ?? 1.11)).toFixed(1),
          ),
          items: composeSnapshotSlate(snap, st, u.ranked_pool, body.k, true),
        },
      },
    };
  },

  feedback: async (body: { user_id: number; item_id: number; clicked: boolean }): Promise<FeedbackResponse> => {
    if ((await resolveMode()) === 'live') {
      return liveRequest<FeedbackResponse>('/feedback', { method: 'POST', body: JSON.stringify(body) });
    }
    const { snap } = await ensureSnapshot();
    const st = memBandit!;
    const key = String(body.item_id);
    const cat = findCategory(snap, body.item_id);
    if (!st.imp[key]) {
      st.imp[key] = 1;
      st.catImp[String(cat)] = (st.catImp[String(cat)] || 0) + 1;
      st.globImp += 1;
    }
    if (body.clicked) {
      st.clk[key] = (st.clk[key] || 0) + 1;
      st.catClk[String(cat)] = (st.catClk[String(cat)] || 0) + 1;
      st.globClk += 1;
    }
    st.feedbackEvents += 1;
    saveBandit(st);
    return { item_id: body.item_id, impressions: st.imp[key] || 0, clicks: st.clk[key] || 0 };
  },

  banditItem: async (itemId: number): Promise<BanditStats> => {
    if ((await resolveMode()) === 'live') return liveRequest<BanditStats>(`/bandit/${itemId}`);
    const { snap } = await ensureSnapshot();
    const p = getPosterior(snap, memBandit!, itemId, findCategory(snap, itemId));
    return { item_id: itemId, alpha: p.a, beta: p.b, impressions: p.imp, clicks: p.clk, mean: p.mean };
  },

  banditOverview: async (limit = 20): Promise<BanditOverview> => {
    if ((await resolveMode()) === 'live') {
      return liveRequest<BanditOverview>(`/api/v1/bandit/overview?limit=${limit}`);
    }
    const { snap } = await ensureSnapshot();
    const st = memBandit!;
    const { alpha0, beta0, cat_shrinkage } = snap.bandit_prior;
    const gCtr = (st.globClk + alpha0) / (st.globImp + alpha0 + beta0);
    const topItems = Object.entries(st.imp)
      .sort(([idA, imA], [idB, imB]) => {
        const diff = (st.clk[idB] || 0) - (st.clk[idA] || 0);
        return diff !== 0 ? diff : imB - imA;
      })
      .slice(0, limit)
      .map(([idStr, im]) => {
        const iid = Number(idStr);
        const cat = findCategory(snap, iid);
        const isCold = snap.cold_items.some((c) => c.item_id === iid) ||
          Object.values(snap.users).some((u) => u.ranked_pool.some((r) => r.item_id === iid && r.is_cold));
        const p = getPosterior(snap, st, iid, cat);
        return {
          item_id: iid,
          category_id: cat,
          is_cold: isCold,
          impressions: im,
          clicks: p.clk,
          alpha: Number(p.a.toFixed(4)),
          beta: Number(p.b.toFixed(4)),
          posterior_mean: Number(p.mean.toFixed(6)),
        };
      });
    const topCategories = Object.entries(st.catImp)
      .sort(([cA, imA], [cB, imB]) => {
        const diff = (st.catClk[cB] || 0) - (st.catClk[cA] || 0);
        return diff !== 0 ? diff : imB - imA;
      })
      .slice(0, limit)
      .map(([cStr, ci]) => {
        const cc = st.catClk[cStr] || 0;
        return {
          category_id: Number(cStr),
          impressions: ci,
          clicks: cc,
          shrunk_ctr: Number(((cc + cat_shrinkage * gCtr) / (ci + cat_shrinkage)).toFixed(6)),
        };
      });
    return {
      backend: 'browser (Beta-Bernoulli)',
      prior: snap.bandit_prior,
      global: { impressions: st.globImp, clicks: st.globClk, posterior_mean: Number(gCtr.toFixed(6)) },
      top_items: topItems,
      top_categories: topCategories,
      tracked_items: Object.keys(st.imp).length,
      tracked_categories: Object.keys(st.catImp).length,
    };
  },

  coldItems: async (limit = 16): Promise<ColdItemsResponse> => {
    if ((await resolveMode()) === 'live') return liveRequest<ColdItemsResponse>(`/api/v1/cold-items?limit=${limit}`);
    const { snap } = await ensureSnapshot();
    const st = memBandit!;
    return {
      cold_threshold: snap.cold_threshold,
      total_cold_items: snap.total_cold_items,
      items: snap.cold_items.slice(0, limit).map((it) => {
        const p = getPosterior(snap, st, it.item_id, it.category_id);
        return {
          item_id: it.item_id,
          category_id: it.category_id,
          pre_cutoff_events: it.pre_cutoff_events,
          price_tier: it.price_tier,
          impressions: p.imp,
          clicks: p.clk,
          alpha: Number(p.a.toFixed(4)),
          beta: Number(p.b.toFixed(4)),
          posterior_mean: Number(p.mean.toFixed(6)),
        };
      }),
    };
  },

  metricsText: async (): Promise<string> => {
    if ((await resolveMode()) === 'live') {
      const r = await fetch(`${BASE}/metrics`);
      if (!r.ok) throw new Error(`${r.status}`);
      return r.text();
    }
    const { snap } = await ensureSnapshot();
    const m = buildMetricsSnapshot(snap, memBandit!);
    const lines = Object.entries(m.counters).flatMap(([k, v]) => [
      `# HELP recsys_${k}_total Cumulative count of ${k.replace(/_/g, ' ')}.`,
      `# TYPE recsys_${k}_total counter`,
      `recsys_${k}_total ${v}`,
    ]);
    lines.push(
      '# HELP recsys_request_latency_ms Client-side reference latency in milliseconds (snapshot mode).',
      '# TYPE recsys_request_latency_ms histogram',
      ...m.histogram.map((b) => `recsys_request_latency_ms_bucket{le="${b.le}"} ${b.count}`),
      `recsys_request_latency_ms_sum ${m.latency_sum_ms.toFixed(3)}`,
      `recsys_request_latency_ms_count ${m.latency_count}`,
    );
    return lines.join('\n') + '\n';
  },
};
