import { MousePointerClick, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../api';
import { Button, Kpi, LoadingBlock, PageHeader, Section, Tag } from '../components/ui';
import { betaCurve } from '../math';
import type { BanditOverview, ColdItemsResponse } from '../types';

export function Exploration({ onToast }: { onToast: (msg: string) => void }) {
  const [data, setData] = useState<BanditOverview | null>(null);
  const [cold, setCold] = useState<ColdItemsResponse | null>(null);
  const [selected, setSelected] = useState<{ label: string; alpha: number; beta: number; mean: number } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ov, ci] = await Promise.all([api.banditOverview(20), api.coldItems(14)]);
      setData(ov);
      setCold(ci);
      if (ov.top_items.length > 0) {
        const t = ov.top_items[0];
        setSelected({ label: `item ${t.item_id}`, alpha: t.alpha, beta: t.beta, mean: t.posterior_mean });
      } else {
        const gMean = ov.global.posterior_mean;
        setSelected({
          label: 'global prior',
          alpha: ov.prior.kappa * gMean,
          beta: ov.prior.kappa * (1 - gMean),
          mean: gMean,
        });
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const clickColdItem = async (itemId: number) => {
    try {
      const fb = await api.feedback({ user_id: 0, item_id: itemId, clicked: true });
      const stats = await api.banditItem(itemId);
      setSelected({ label: `item ${itemId}`, alpha: stats.alpha, beta: stats.beta, mean: stats.mean });
      onToast(`Recorded click on cold item ${fb.item_id} → Beta(${stats.alpha.toFixed(2)}, ${stats.beta.toFixed(2)})`);
      load();
    } catch (e) {
      onToast(`Error: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  if (loading && !data) return <LoadingBlock label="Loading live bandit state…" />;
  if (error || !data) return <div className="text-madder text-[14px]">Failed to load bandit state: {error}</div>;

  const priorAlpha = data.prior.alpha0;
  const priorBeta = data.prior.beta0;
  const xMax = selected ? Math.min(0.95, Math.max(0.15, selected.mean * 3.5)) : 0.2;
  const curveSel = selected ? betaCurve(selected.alpha, selected.beta, xMax, 80) : [];
  const curvePrior = betaCurve(priorAlpha, priorBeta, xMax, 80);
  const mergedCurve = curveSel.map((pt, i) => ({
    ctr: pt.x,
    posterior: pt.y,
    prior: curvePrior[i]?.y ?? 0,
  }));

  return (
    <div>
      <PageHeader
        title="Exploration"
        subtitle="Non-contextual hierarchical Beta-Bernoulli Thompson Sampling (global → category → item). Honest CTR-scale priors prevent Beta(1,1) cold-start inflation."
        actions={
          <Button onClick={load}>
            <RefreshCw className="w-4 h-4" />
            Refresh state
          </Button>
        }
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-6 pt-4 border-t border-rule mb-9">
        <Kpi
          value={data.backend}
          label="Counter state backend"
          detail="HINCRBY / HMGET atomic"
          detailTone={data.backend === 'redis' ? 'ok' : 'warn'}
        />
        <Kpi
          value={`${(data.global.posterior_mean * 100).toFixed(data.global.posterior_mean < 0.001 ? 4 : 2)}%`}
          label="Global posterior CTR"
          detail={`${data.global.clicks.toLocaleString()} ${data.global.clicks === 1 ? 'click' : 'clicks'} / ${data.global.impressions.toLocaleString()} imps`}
        />
        <Kpi
          value={data.tracked_items.toLocaleString()}
          label="Items tracked online"
          detail={`${data.tracked_categories.toLocaleString()} categories`}
        />
        <Kpi
          value={`${data.prior.n_explore} / 10`}
          label="Explore slots per slate"
          detail={`Positions ${data.prior.explore_positions.map((p) => p + 1).join(' & ')}`}
          detailTone="warn"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_380px] gap-10">
        <div className="space-y-9 min-w-0">
          <Section
            title={selected ? `Posterior density — ${selected.label}` : 'Posterior density'}
            meta={
              selected
                ? `Beta(α=${selected.alpha.toFixed(2)}, β=${selected.beta.toFixed(2)}) · mean ${(selected.mean * 100).toFixed(2)}%`
                : undefined
            }
          >
            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={mergedCurve} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                  <XAxis
                    dataKey="ctr"
                    tickCount={6}
                    tickFormatter={(v) => `${Number(v).toFixed(1)}%`}
                    tick={{ fontSize: 12, fill: '#47566A' }}
                    axisLine={{ stroke: '#D2D9E0' }}
                  />
                  <YAxis tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(v: number) => v.toFixed(2)}
                    labelFormatter={(l) => `CTR = ${l}%`}
                    contentStyle={{
                      background: '#FAFBFC',
                      border: '1px solid #D2D9E0',
                      borderRadius: 8,
                      fontSize: 13,
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="prior"
                    name={`Global prior Beta(${priorAlpha}, ${priorBeta})`}
                    stroke="#7A8794"
                    fill="#E8ECF0"
                    fillOpacity={0.55}
                    strokeDasharray="4 4"
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="posterior"
                    name={selected?.label || 'Posterior'}
                    stroke="#0D5C6D"
                    strokeWidth={2}
                    fill="#D5E8EB"
                    fillOpacity={0.75}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[12.5px] text-ink3 mt-2 font-mono">
              g = (C_glob + α₀) / (N_glob + α₀ + β₀) · m_c = (C_c + {data.prior.cat_shrinkage}·g) / (N_c +{' '}
              {data.prior.cat_shrinkage}) · α_i = {data.prior.kappa}·m_c + c_i
            </p>
          </Section>

          <Section title="Top tracked arms" meta="Click any row to plot its Beta curve">
            {data.top_items.length === 0 ? (
              <p className="text-[13.5px] text-ink3 py-4">
                No impressions recorded in bandit state yet. Serve a slate in Playground or click a cold item on the
                right to watch posteriors evolve live.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-[13.5px] tabular">
                  <thead>
                    <tr className="text-left text-[12.5px] text-ink2 border-b border-rule">
                      <th className="pb-2 pr-4 font-semibold">Item</th>
                      <th className="pb-2 pr-4 font-semibold">Category</th>
                      <th className="pb-2 pr-4 font-semibold text-right">Imp</th>
                      <th className="pb-2 pr-4 font-semibold text-right">Clicks</th>
                      <th className="pb-2 pr-4 font-semibold text-right">α / β</th>
                      <th className="pb-2 font-semibold text-right">Mean CTR</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {data.top_items.map((it) => (
                      <tr
                        key={it.item_id}
                        onClick={() =>
                          setSelected({
                            label: `item ${it.item_id}`,
                            alpha: it.alpha,
                            beta: it.beta,
                            mean: it.posterior_mean,
                          })
                        }
                        className="cursor-pointer hover:bg-petrol-xl/60 transition-colors"
                      >
                        <td className="py-2 pr-4 font-mono text-ink">
                          {it.item_id}{' '}
                          {it.is_cold && (
                            <span className="ml-1">
                              <Tag tone="cold">cold</Tag>
                            </span>
                          )}
                        </td>
                        <td className="py-2 pr-4 text-ink2">cat {it.category_id}</td>
                        <td className="py-2 pr-4 text-right">{it.impressions}</td>
                        <td className="py-2 pr-4 text-right font-semibold text-petrol">{it.clicks}</td>
                        <td className="py-2 pr-4 text-right font-mono text-[12px] text-ink2">
                          {it.alpha.toFixed(1)} / {it.beta.toFixed(1)}
                        </td>
                        <td className="py-2 text-right font-semibold">{(it.posterior_mean * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Section>
        </div>

        <aside className="space-y-8">
          <Section
            title="Live cold-item pool"
            meta={cold ? `${cold.total_cold_items.toLocaleString()} items ≤${cold.cold_threshold} ev` : undefined}
          >
            <p className="text-[13px] text-ink2 mb-3 leading-snug">
              Simulate a click on a real cold RetailRocket item and watch its posterior density and category prior
              update immediately.
            </p>
            <div className="divide-y divide-rule2">
              {cold?.items.slice(0, 10).map((it) => (
                <div key={it.item_id} className="py-2 flex items-center justify-between gap-2 text-[12.5px]">
                  <div className="min-w-0">
                    <div className="font-mono text-ink font-medium">{it.item_id}</div>
                    <div className="text-ink3 tabular">
                      cat {it.category_id} · {it.pre_cutoff_events} ev · {(it.posterior_mean * 100).toFixed(2)}%
                    </div>
                  </div>
                  <Button size="sm" onClick={() => clickColdItem(it.item_id)}>
                    <MousePointerClick className="w-3.5 h-3.5" />
                    Click
                  </Button>
                </div>
              ))}
            </div>
          </Section>
        </aside>
      </div>
    </div>
  );
}
