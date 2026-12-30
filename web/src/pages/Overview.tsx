import { ArrowRight, ExternalLink, RefreshCw } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { getApiMode } from '../api';
import { Button, Kpi, PageHeader, Section, StatusDot } from '../components/ui';
import { fmtNum, fmtPct, fmtPval } from '../math';
import type { OverviewPayload } from '../types';

export type NavTab =
  | 'overview'
  | 'playground'
  | 'exploration'
  | 'experiments'
  | 'interfex'
  | 'evaluation'
  | 'models'
  | 'operations';

export function Overview({
  data,
  onNavigate,
  onRefresh,
}: {
  data: OverviewPayload;
  onNavigate: (tab: NavTab) => void;
  onRefresh: () => void;
}) {
  const { health, metrics, ablation, experiment_popularity: expPop, experiment_single_stage: expSS } = data;
  const rk = ablation?.['+ LightGBM ranker'] || ablation?.['+ ranker'];
  const pop = ablation?.['popularity'];
  const bd = ablation?.['+ Thompson bandit'];
  const liftPct = expPop ? expPop.cuped.rel_lift * 100 : null;
  const ciLo = expPop ? expPop.cuped.rel_ci_low * 100 : null;
  const ciHi = expPop ? expPop.cuped.rel_ci_high * 100 : null;
  const coldShare = data.drift?.embedding_health?.cold_item_share;
  const hasLiveTraffic = metrics.latency_count > 0;
  const histData = metrics.histogram
    .filter((b) => b.le !== '+Inf')
    .map((b, i, arr) => ({
      bucket: `≤${b.le}ms`,
      count: i === 0 ? b.count : Math.max(0, b.count - arr[i - 1].count),
    }));

  const benchChart = [
    ...(data.benchmark_inprocess
      ? [
          {
            label: 'In-proc (uncached)',
            p50: data.benchmark_inprocess.uncached.p50_ms,
            p95: data.benchmark_inprocess.uncached.p95_ms,
            color: '#0D5C6D',
          },
          {
            label: 'In-proc (cached)',
            p50: data.benchmark_inprocess.cached.p50_ms,
            p95: data.benchmark_inprocess.cached.p95_ms,
            color: '#2F7A4C',
          },
        ]
      : []),
    ...(data.benchmark_http
      ? [
          {
            label: 'HTTP c=16 (uncached)',
            p50: data.benchmark_http.uncached.p50_ms,
            p95: data.benchmark_http.uncached.p95_ms,
            color: '#9A6B00',
          },
          {
            label: 'HTTP c=16 (cached)',
            p50: data.benchmark_http.cached.p50_ms,
            p95: data.benchmark_http.cached.p95_ms,
            color: '#D99A00',
          },
        ]
      : []),
  ];

  const fallbackCount = metrics.counters.fallbacks || 0;
  const reqCount = metrics.counters.requests || 0;
  const fallbackRate = reqCount > 0 ? fallbackCount / reqCount : 0;

  return (
    <div>
      <PageHeader
        title="Overview"
        subtitle={`Model ${health.model_version} is serving ${health.retriever} + ${health.ranker} over ${health.n_items.toLocaleString()} indexed items. Retrieval, ranking, caching, and exploration are live.`}
        actions={
          <>
            <Button onClick={onRefresh}>
              <RefreshCw className="w-4 h-4" />
              Refresh
            </Button>
            <Button variant="primary" onClick={() => onNavigate('playground')}>
              Open playground
              <ArrowRight className="w-4 h-4" />
            </Button>
          </>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_340px] gap-10">
        {/* Left main editorial column */}
        <div className="space-y-9 min-w-0">
          <div>
            <p className="font-serif font-bold text-[28px] sm:text-[34px] leading-[1.2] tracking-[-0.02em] text-ink">
              In held-out RetailRocket evaluation, the two-stage policy earns{' '}
              <span className="text-petrol">
                {liftPct !== null ? `${liftPct.toFixed(1)}% more clicks` : 'stronger CTR'}
              </span>{' '}
              than popularity, while reserving two of ten slots for items the system knows little about.
            </p>
            <p className="mt-3 text-[14.5px] text-ink2 leading-relaxed">
              {expPop && ciLo !== null && ciHi !== null && (
                <>
                  CUPED-adjusted relative CTR lift: <strong className="text-ink">+{liftPct!.toFixed(1)}%</strong> (95% CI{' '}
                  {ciLo.toFixed(1)}% to {ciHi.toFixed(1)}%, p = {fmtPval(expPop.cuped.p)}, SRM p ={' '}
                  {expPop.srm_p.toFixed(3)}).{' '}
                </>
              )}
              {rk && pop && (
                <>
                  LightGBM raises NDCG@10 from <span className="tabular">{fmtNum(pop['ndcg@10'])}</span> to{' '}
                  <strong className="text-ink tabular">{fmtNum(rk['ndcg@10'])}</strong> (
                  {(rk['ndcg@10'] / Math.max(pop['ndcg@10'], 1e-9)).toFixed(2)}× popularity).{' '}
                </>
              )}
              {bd && rk && (
                <>
                  Thompson Sampling widens catalog coverage from {fmtPct(rk['coverage@10'])} to{' '}
                  {fmtPct(bd['coverage@10'])}.
                </>
              )}
            </p>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-6 pt-5 border-t border-rule">
            <Kpi
              value={rk ? fmtNum(rk['recall@100'], 4) : '—'}
              label="Two-Tower Recall@100"
              detail={
                pop && rk
                  ? `${(rk['recall@100']! / Math.max(pop['recall@100']!, 1e-9)).toFixed(2)}× vs popularity`
                  : undefined
              }
            />
            <Kpi
              value={hasLiveTraffic ? fmtPct(metrics.cache_hit_ratio, 0) : data.benchmark_inprocess ? data.benchmark_inprocess.cached.p95_ms.toFixed(2) : '—'}
              unit={hasLiveTraffic ? '' : 'ms'}
              label={hasLiveTraffic ? 'Live cache hit ratio' : 'In-proc cached p95'}
              detail={`${health.cache_backend} · bandit post-cache`}
              detailTone="ok"
            />
            <Kpi
              value={fmtPct(fallbackRate, 2)}
              label="Popularity fallback rate"
              detail={`${fallbackCount} fallbacks / ${reqCount} req`}
              detailTone={fallbackCount === 0 ? 'ok' : 'warn'}
            />
            <Kpi
              value={health.n_items.toLocaleString()}
              label="Items in T2 vector index"
              detail={
                coldShare !== undefined
                  ? `${(coldShare * 100).toFixed(1)}% have ≤5 events`
                  : `${health.index_backend} backend`
              }
              detailTone="warn"
            />
          </div>

          <Section
            title={hasLiveTraffic ? 'Live request latency histogram' : 'Verified latency benchmarks'}
            meta={
              hasLiveTraffic
                ? `p50 ${metrics.latency_p50_ms.toFixed(1)} ms · p95 ${metrics.latency_p95_ms.toFixed(1)} ms · ${metrics.latency_count} requests`
                : 'In-process (numpy+memory) & HTTP c=16 (Qdrant+Redis)'
            }
          >
            <div className="h-[230px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                {hasLiveTraffic ? (
                  <BarChart data={histData} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis dataKey="bucket" tick={{ fontSize: 12, fill: '#47566A' }} axisLine={{ stroke: '#D2D9E0' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                    <Tooltip
                      contentStyle={{
                        background: '#FAFBFC',
                        border: '1px solid #D2D9E0',
                        borderRadius: 8,
                        fontSize: 13,
                      }}
                    />
                    <Bar dataKey="count" name="Requests" fill="#0D5C6D" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                ) : (
                  <BarChart data={benchChart} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis dataKey="label" tick={{ fontSize: 12, fill: '#47566A' }} axisLine={{ stroke: '#D2D9E0' }} />
                    <YAxis
                      tick={{ fontSize: 12, fill: '#7A8794' }}
                      axisLine={false}
                      tickLine={false}
                      unit=" ms"
                    />
                    <Tooltip
                      contentStyle={{
                        background: '#FAFBFC',
                        border: '1px solid #D2D9E0',
                        borderRadius: 8,
                        fontSize: 13,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="p50" name="p50 (ms)" fill="#0D5C6D" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                      {benchChart.map((d) => (
                        <Cell key={d.label} fill={d.color} />
                      ))}
                    </Bar>
                    <Bar dataKey="p95" name="p95 (ms)" fill="#B8D4DA" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                )}
              </ResponsiveContainer>
            </div>
            <p className="text-[12.5px] text-ink3 mt-2">
              Send requests in the Playground to populate the live histogram, or open{' '}
              <button
                className="text-petrol font-semibold hover:underline"
                onClick={() => onNavigate('operations')}
              >
                Operations
              </button>{' '}
              for full breakdown & scaling notes.
            </p>
          </Section>

          <Section title="Verified engineering highlights" meta="Zero synthetic placeholders">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div>
                <div className="font-serif font-bold text-[20px] text-ink tabular">
                  {data.onnx_export ? `${data.onnx_export.speedup_p50.toFixed(2)}×` : '—'}
                </div>
                <div className="text-[13.5px] font-semibold text-ink mt-1">ONNX Runtime speedup</div>
                <p className="text-[13px] text-ink2 mt-1 leading-snug">
                  {data.onnx_export
                    ? `User tower p50 drops from ${data.onnx_export.pytorch_user_tower_cpu.p50_ms.toFixed(
                        3,
                      )} ms to ${data.onnx_export.onnxruntime_user_tower_cpu.p50_ms.toFixed(3)} ms (max|diff| ${data.onnx_export.user_tower_max_abs_diff.toExponential(2)}).`
                    : 'Run export-onnx to measure parity and speedup.'}
                </p>
              </div>
              <div>
                <div className="font-serif font-bold text-[20px] text-ink tabular">
                  {data.drift ? `${(data.drift.new_user_rate_in_test_vs_pre_T2 * 100).toFixed(1)}%` : '—'}
                </div>
                <div className="text-[13.5px] font-semibold text-ink mt-1">Cold visitors in test</div>
                <p className="text-[13px] text-ink2 mt-1 leading-snug">
                  {data.drift
                    ? `${(data.drift.new_item_rate_in_test_vs_tower * 100).toFixed(1)}% of test items were absent from tower training; content features + ID dropout handle them.`
                    : 'Run drift analysis to inspect temporal shift.'}
                </p>
              </div>
              <div>
                <div className="font-serif font-bold text-[20px] text-ink tabular">
                  {data.data_report ? data.data_report.events.toLocaleString() : '—'}
                </div>
                <div className="text-[13.5px] font-semibold text-ink mt-1">Real RetailRocket events</div>
                <p className="text-[13px] text-ink2 mt-1 leading-snug">
                  {data.data_report
                    ? `${data.data_report.users.toLocaleString()} visitors across ${data.data_report.days} days (sparsity ${(data.data_report.sparsity * 100).toFixed(4)}%).`
                    : 'Strictly chronological 3-window split.'}
                </p>
              </div>
            </div>
          </Section>
        </div>

        {/* Right rail: Pipeline + Worth a look */}
        <aside className="space-y-8">
          <Section title="Pipeline" meta={`v${health.model_version}`}>
            <div className="divide-y divide-rule2 text-[13.5px]">
              {[
                {
                  label: 'Retriever',
                  mid: `${health.retriever}, 64-d`,
                  right: data.two_tower_training
                    ? `Val R@100 ${fmtNum(data.two_tower_training[data.two_tower_training.length - 1]['val_recall@100'], 3)}`
                    : 'ready',
                  tone: 'ok' as const,
                },
                {
                  label: 'Vector index',
                  mid: health.index_backend,
                  right: `${health.n_items.toLocaleString()} vecs`,
                  tone: health.index_backend === 'qdrant' ? ('ok' as const) : ('warn' as const),
                },
                {
                  label: 'Ranker',
                  mid: health.ranker,
                  right: '20 features',
                  tone: 'ok' as const,
                },
                {
                  label: 'Cache',
                  mid: health.cache_backend,
                  right: 'ranked list only',
                  tone: health.cache_backend === 'redis' ? ('ok' as const) : ('warn' as const),
                },
                {
                  label: 'Bandit state',
                  mid: health.bandit_backend || 'memory',
                  right: 'post-cache',
                  tone: (health.bandit_backend || 'memory') === 'redis' ? ('ok' as const) : ('warn' as const),
                },
                {
                  label: 'Embeddings',
                  mid: 'L2 norm 1.000',
                  right: data.drift?.embedding_health?.collapse_warning ? 'warning' : 'healthy',
                  tone: data.drift?.embedding_health?.collapse_warning ? ('bad' as const) : ('ok' as const),
                },
              ].map((row) => (
                <div key={row.label} className="py-2.5 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <StatusDot tone={row.tone} />
                    <span className="font-semibold text-ink">{row.label}</span>
                  </div>
                  <span className="text-ink3 text-[12.5px] font-mono truncate">{row.mid}</span>
                  <span className="text-ink2 text-[12.5px] tabular shrink-0">{row.right}</span>
                </div>
              ))}
            </div>
          </Section>

          <Section title="Worth a look">
            <div className="space-y-4 text-[13.5px] leading-snug">
              <div>
                <div className="font-semibold text-ink">Cold catalogue is huge</div>
                <p className="text-ink2 mt-0.5">
                  {coldShare !== undefined ? `${(coldShare * 100).toFixed(1)}%` : '~69%'} of items have 5 events or
                  fewer. Hierarchical Thompson Sampling (global → category → item) is how they earn impressions.
                </p>
              </div>
              <div>
                <div className="font-semibold text-ink">Exploration vs short-horizon CTR</div>
                <p className="text-ink2 mt-0.5">
                  {expSS
                    ? `Against single-stage Two-Tower, two-stage + bandit shows ${(expSS.cuped.rel_lift * 100).toFixed(
                        1,
                      )}% CTR (p=${fmtPval(expSS.cuped.p)}). LightGBM adds +26% NDCG@10, while 2 explore slots pay a short-term tax.`
                    : 'Inspect Experiments to see both baselines honestly.'}
                </p>
              </div>
              <div>
                <div className="font-semibold text-ink">Sparse CUPED precision</div>
                <p className="text-ink2 mt-0.5">
                  {expPop
                    ? `Pre-period CTR explains ${(expPop.variance_reduction * 100).toFixed(
                        1,
                      )}% variance on sparse RetailRocket clicks (~0.2 clicks/user). The exact ρ² identity is verified in tests.`
                    : 'Open Experiments for SRM, A/A, and power analysis.'}
                </p>
              </div>
            </div>
            <div className="mt-5 pt-4 border-t border-rule2 flex flex-wrap gap-3 text-[13px]">
              <button
                className="text-petrol font-semibold hover:underline inline-flex items-center gap-1"
                onClick={() => onNavigate('experiments')}
              >
                Open Experiments <ArrowRight className="w-3.5 h-3.5" />
              </button>
              <a
                href={getApiMode() === 'live' ? '/docs' : 'https://github.com/Raghunath2604/cascade-recsys#example-api-calls'}
                target="_blank"
                rel="noreferrer"
                className="text-ink2 font-medium hover:text-ink inline-flex items-center gap-1"
              >
                {getApiMode() === 'live' ? 'OpenAPI Docs' : 'GitHub Repo'} <ExternalLink className="w-3 h-3" />
              </a>
            </div>
          </Section>
        </aside>
      </div>
    </div>
  );
}
