import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api';
import { Kpi, PageHeader, Section, StatusDot, Tag } from '../components/ui';
import { fmtPct } from '../math';
import type { AllReportsPayload, MetricsSnapshot } from '../types';

export function Operations({ reports }: { reports: AllReportsPayload }) {
  const [snap, setSnap] = useState<MetricsSnapshot | null>(null);
  const [promText, setPromText] = useState<string>('');
  const [showProm, setShowProm] = useState(false);

  useEffect(() => {
    let alive = true;
    const poll = () => {
      api
        .metricsSnapshot()
        .then((s) => alive && setSnap(s))
        .catch(() => undefined);
    };
    poll();
    const id = setInterval(poll, 2500);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  useEffect(() => {
    if (!showProm) return;
    api
      .metricsText()
      .then(setPromText)
      .catch((e) => setPromText(String(e)));
  }, [showProm]);

  const inproc = reports.benchmark_inprocess;
  const http = reports.benchmark_http;

  const histData = snap
    ? snap.histogram
        .filter((b) => b.le !== '+Inf')
        .map((b, i, arr) => ({
          bucket: `≤${b.le}`,
          count: i === 0 ? b.count : Math.max(0, b.count - arr[i - 1].count),
        }))
    : [];

  return (
    <div>
      <PageHeader
        title="Operations"
        subtitle="Live FastAPI telemetry (polled every 2.5s), verified in-process vs HTTP latency benchmarks, graceful-degradation matrix, and the 100× scaling roadmap."
      />

      <div className="space-y-10">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-6 pt-4 border-t border-rule">
          <Kpi
            value={(snap?.counters.requests ?? 0).toLocaleString()}
            label="Requests served"
            detail={`${snap?.counters.feedback_events ?? 0} feedback ${(snap?.counters.feedback_events ?? 0) === 1 ? 'event' : 'events'}`}
          />
          <Kpi
            value={fmtPct(snap?.cache_hit_ratio ?? 0, 1)}
            label="Cache hit ratio"
            detail={`${snap?.health?.cache_backend ?? '—'} backend`}
          />
          <Kpi
            value={snap && snap.latency_count > 0 ? snap.latency_p95_ms.toFixed(1) : '—'}
            unit={snap && snap.latency_count > 0 ? 'ms' : ''}
            label="Live p95 latency"
            detail={snap && snap.latency_count > 0 ? `p50 ${snap.latency_p50_ms.toFixed(1)} ms` : 'Awaiting traffic'}
          />
          <Kpi
            value={String(snap?.counters.fallbacks ?? 0)}
            label="Fallbacks triggered"
            detail={`${(snap?.explore_slots_per_req ?? 0).toFixed(2)} explore slots/req`}
            detailTone={(snap?.counters.fallbacks ?? 0) === 0 ? 'ok' : 'warn'}
          />
        </div>

        {/* Benchmarks */}
        <Section
          title="Latency & throughput benchmarks"
          meta={
            inproc
              ? `${inproc.hardware.cpu_count} logical CPUs · ${inproc.requests.toLocaleString()} requests`
              : undefined
          }
        >
          <div className="overflow-x-auto">
            <table className="w-full text-[13.5px] tabular">
              <thead>
                <tr className="text-left text-ink2 border-b border-rule">
                  <th className="pb-2 pr-3 font-semibold">Mode & stack</th>
                  <th className="pb-2 pr-3 font-semibold">Phase</th>
                  <th className="pb-2 pr-3 font-semibold text-right">p50 ms</th>
                  <th className="pb-2 pr-3 font-semibold text-right">p95 ms</th>
                  <th className="pb-2 pr-3 font-semibold text-right">p99 ms</th>
                  <th className="pb-2 font-semibold text-right">QPS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule2">
                {inproc && (
                  <>
                    <tr>
                      <td className="py-2.5 pr-3 font-semibold text-ink">
                        In-process ({inproc.index_backend} + {inproc.cache_backend})
                      </td>
                      <td className="py-2.5 pr-3 text-ink2">Uncached</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{inproc.uncached.p50_ms.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{inproc.uncached.p95_ms.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{inproc.uncached.p99_ms.toFixed(2)}</td>
                      <td className="py-2.5 text-right font-mono font-semibold">{inproc.uncached.qps.toFixed(0)}</td>
                    </tr>
                    <tr className="bg-petrol-xl/40">
                      <td className="py-2.5 pr-3 font-semibold text-ink">
                        In-process ({inproc.index_backend} + {inproc.cache_backend})
                      </td>
                      <td className="py-2.5 pr-3 text-ink2">Cached ranked + live bandit</td>
                      <td className="py-2.5 pr-3 text-right font-mono font-bold text-petrol">
                        {inproc.cached.p50_ms.toFixed(2)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono font-bold text-petrol">
                        {inproc.cached.p95_ms.toFixed(2)}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono">{inproc.cached.p99_ms.toFixed(2)}</td>
                      <td className="py-2.5 text-right font-mono font-bold text-petrol">
                        {inproc.cached.qps.toFixed(0)}
                      </td>
                    </tr>
                  </>
                )}
                {http && (
                  <>
                    <tr>
                      <td className="py-2.5 pr-3 font-semibold text-ink">
                        HTTP c={http.concurrency} ({http.index_backend} + {http.cache_backend} +{' '}
                        {http.bandit_backend || 'memory'})
                      </td>
                      <td className="py-2.5 pr-3 text-ink2">Uncached</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{http.uncached.p50_ms.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{http.uncached.p95_ms.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{http.uncached.p99_ms.toFixed(2)}</td>
                      <td className="py-2.5 text-right font-mono font-semibold">{http.uncached.qps.toFixed(0)}</td>
                    </tr>
                    <tr>
                      <td className="py-2.5 pr-3 font-semibold text-ink">
                        HTTP c={http.concurrency} ({http.index_backend} + {http.cache_backend} +{' '}
                        {http.bandit_backend || 'memory'})
                      </td>
                      <td className="py-2.5 pr-3 text-ink2">Cached ranked + live bandit</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{http.cached.p50_ms.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{http.cached.p95_ms.toFixed(2)}</td>
                      <td className="py-2.5 pr-3 text-right font-mono">{http.cached.p99_ms.toFixed(2)}</td>
                      <td className="py-2.5 text-right font-mono font-semibold">{http.cached.qps.toFixed(0)}</td>
                    </tr>
                  </>
                )}
              </tbody>
            </table>
          </div>
          {inproc && (
            <p className="text-[12.5px] text-ink3 mt-3">
              Hardware: {inproc.hardware.processor} · {inproc.hardware.platform} · Python {inproc.hardware.python}.
              {inproc.uncached.breakdown_mean_ms && (
                <>
                  {' '}
                  Mean uncached breakdown:{' '}
                  {Object.entries(inproc.uncached.breakdown_mean_ms)
                    .map(([k, v]) => `${k}=${v.toFixed(2)}ms`)
                    .join(', ')}
                  .
                </>
              )}
            </p>
          )}
        </Section>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">
          <Section title="Live latency buckets (ms)" meta="Prometheus histogram">
            <div className="h-[220px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histData} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11.5, fill: '#47566A' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11.5, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                  <Tooltip
                    contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                  />
                  <Bar dataKey="count" name="Requests" fill="#0D5C6D" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <button
              onClick={() => setShowProm((v) => !v)}
              className="mt-3 text-[13px] text-petrol font-semibold hover:underline"
            >
              {showProm ? 'Hide raw /metrics exposition' : 'Inspect raw Prometheus /metrics'}
            </button>
            {showProm && (
              <pre className="mt-2 bg-[#0E1A26] text-[#DCE6F0] rounded-[9px] p-3.5 text-[11.5px] font-mono overflow-x-auto max-h-[220px]">
                {promText || 'Loading…'}
              </pre>
            )}
          </Section>

          <Section title="Graceful degradation matrix" meta="Zero hard 500s">
            <div className="divide-y divide-rule2 text-[13.5px]">
              {[
                { fail: 'Qdrant unreachable', fb: 'Exact NumPy cosine index', tag: 'ok' as const },
                { fail: 'Redis cache down', fb: 'In-process TTL LRU MemoryCache', tag: 'ok' as const },
                { fail: 'Redis bandit down', fb: 'Thread-safe local BanditState', tag: 'ok' as const },
                { fail: 'Corrupt bandit JSON', fb: 'Log warning + start fresh', tag: 'ok' as const },
                { fail: 'Cold / unknown visitor', fb: 'Recency-weighted popularity', tag: 'warn' as const },
                { fail: 'Ranker / retrieval exception', fb: 'Popularity + recsys_fallbacks_total++', tag: 'warn' as const },
              ].map((r) => (
                <div key={r.fail} className="py-2.5 flex items-center justify-between gap-3">
                  <span className="flex items-center gap-2 font-medium text-ink">
                    <StatusDot tone={r.tag} />
                    {r.fail}
                  </span>
                  <Tag tone="neutral">{r.fb}</Tag>
                </div>
              ))}
            </div>
          </Section>
        </div>

        <Section title="100× scaling roadmap" meta="From laptop stack to multi-region serving">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-6 text-[13px] text-ink2 leading-snug">
            <div>
              <div className="font-bold text-ink mb-1">1. Retrieval</div>
              Qdrant sharded cluster with scalar/PQ quantization, blue/green collection swaps keyed by{' '}
              <span className="font-mono">model_version</span>, ONNX Runtime user-tower inference (verified 6.15× faster
              CPU p50).
            </div>
            <div>
              <div className="font-bold text-ink mb-1">2. Feature store</div>
              Move <span className="font-mono">FeatureStore</span> to Redis/Feast fed by Kafka + Flink streaming
              aggregations; preserve single <span className="font-mono">pair_features()</span> contract with automated
              skew alerts.
            </div>
            <div>
              <div className="font-bold text-ink mb-1">3. Ranker & bandit</div>
              Compile LightGBM via Treelite/ONNX, run N workers sharing <span className="font-mono">RedisBanditState</span>,
              upgrade to contextual LinUCB / position-debiased updates.
            </div>
            <div>
              <div className="font-bold text-ink mb-1">4. Experimentation (Interfex)</div>
              Already powered by <span className="font-mono">interfex</span> (CUPED, cluster ICC/DEFF, O’Brien-Fleming /
              mSPRT monitoring, BH/Holm/Bonferroni). Next step at 100×: stream live exposure logs from Kafka into
              warehouse-backed switchback & geo-holdout pipelines.
            </div>
          </div>
        </Section>
      </div>
    </div>
  );
}
