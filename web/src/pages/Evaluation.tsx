import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { PageHeader, Section, Tag } from '../components/ui';
import { fmtNum, fmtPct } from '../math';
import type { AllReportsPayload } from '../types';

export function Evaluation({ reports }: { reports: AllReportsPayload }) {
  const ab = reports.ablation;
  const drift = reports.drift;

  const policies = ab ? Object.entries(ab) : [];
  const maxNdcg = Math.max(...policies.map(([, m]) => m['ndcg@10'] || 0), 0.001);
  const segData = policies.map(([name, m]) => ({
    policy: name.replace(' (baseline)', '').replace(' retrieval', ''),
    Cold: m['ndcg@10[cold_users]'] ?? 0,
    Warm: m['ndcg@10[warm_users]'] ?? 0,
  }));
  const sampleFirst = policies[0]?.[1];

  return (
    <div>
      <PageHeader
        title="Evaluation"
        subtitle={`Out-of-time ablation on ${sampleFirst?.n_users?.toLocaleString() ?? '5,000'} RetailRocket visitors with history. Every row is scored on the held-out test window, strictly on items new to the user.`}
      />

      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_360px] gap-10">
        <div className="space-y-9 min-w-0">
          <Section title="Ablation" meta="each row adds one stage">
            <div className="overflow-x-auto">
              <table className="w-full text-[13.5px] tabular">
                <thead>
                  <tr className="text-left text-[12.5px] text-ink2 border-b border-rule">
                    <th className="pb-2.5 pr-3 font-semibold">Policy</th>
                    <th className="pb-2.5 pr-4 font-semibold min-w-[160px]">NDCG@10</th>
                    <th className="pb-2.5 pr-3 font-semibold text-right">R@10</th>
                    <th className="pb-2.5 pr-3 font-semibold text-right">R@100</th>
                    <th className="pb-2.5 pr-3 font-semibold text-right">MRR@10</th>
                    <th className="pb-2.5 pr-3 font-semibold text-right">Cov</th>
                    <th className="pb-2.5 pr-3 font-semibold text-right">Div</th>
                    <th className="pb-2.5 pr-3 font-semibold text-right">Cold</th>
                    <th className="pb-2.5 font-semibold text-right">Sim CTR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule2">
                  {policies.map(([name, m]) => {
                    const isBest = name.includes('LightGBM') || name.includes('+ ranker');
                    const isBandit = name.includes('bandit');
                    const barColor = isBandit ? '#D99A00' : isBest ? '#0D5C6D' : '#7CA3AC';
                    return (
                      <tr key={name} className={isBest ? 'bg-petrol-xl/45' : ''}>
                        <td className={`py-3 pr-3 whitespace-nowrap ${isBest ? 'font-bold text-ink' : 'text-ink'}`}>
                          {name}
                        </td>
                        <td className="py-3 pr-4">
                          <div className="flex items-center gap-2.5">
                            <div className="flex-1 h-2.5 bg-panel rounded-full overflow-hidden max-w-[120px]">
                              <div
                                className="h-full rounded-full"
                                style={{
                                  width: `${Math.max(2, (m['ndcg@10'] / maxNdcg) * 100)}%`,
                                  backgroundColor: barColor,
                                }}
                              />
                            </div>
                            <span className={`font-mono text-[13px] ${isBest ? 'font-bold text-ink' : ''}`}>
                              {fmtNum(m['ndcg@10'], 4)}
                            </span>
                          </div>
                        </td>
                        <td className="py-3 pr-3 text-right font-mono">{fmtNum(m['recall@10'], 4)}</td>
                        <td className="py-3 pr-3 text-right font-mono">{m['recall@100'] !== null ? fmtNum(m['recall@100'], 4) : '—'}</td>
                        <td className="py-3 pr-3 text-right font-mono">{fmtNum(m['mrr@10'], 4)}</td>
                        <td className="py-3 pr-3 text-right font-mono">{fmtNum(m['coverage@10'], 4)}</td>
                        <td className="py-3 pr-3 text-right font-mono">{fmtNum(m['diversity@10'], 2)}</td>
                        <td className="py-3 pr-3 text-right font-mono">{fmtPct(m['cold_item_share@10'], 0)}</td>
                        <td className={`py-3 text-right font-mono ${isBandit || isBest ? 'font-bold text-ink' : ''}`}>
                          {fmtPct(m.sim_ctr, 2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-6 pt-5 border-t border-rule2 text-[13px]">
              <div>
                <div className="font-bold text-ink">Two-Tower crushes SVD</div>
                <p className="text-ink2 mt-1 leading-snug">
                  Recall@100 jumps from 0.0229 (SVD) to 0.0625 (Two-Tower) — 2.73× better candidate generation on
                  sparse RetailRocket histories.
                </p>
              </div>
              <div>
                <div className="font-bold text-ink">The ranker earns its place</div>
                <p className="text-ink2 mt-1 leading-snug">
                  LightGBM lifts NDCG@10 from 0.0116 to 0.0146 (+26% over Two-Tower, 3.74× popularity) and MRR@10 to
                  0.0152.
                </p>
              </div>
              <div>
                <div className="font-bold text-ink">Exploration is a trade</div>
                <p className="text-ink2 mt-1 leading-snug">
                  Thompson Sampling lifts catalog coverage from 9.2% to 11.0% and cold-item share from 7.6% to 9.8%,
                  keeping sim CTR at 0.48%.
                </p>
              </div>
            </div>
          </Section>

          {drift && (
            <Section
              title="Data & embedding drift (PSI / KS)"
              meta={`${(drift.new_user_rate_in_test_vs_pre_T2 * 100).toFixed(1)}% unseen test users · ${(drift.new_item_rate_in_test_vs_tower * 100).toFixed(1)}% unseen test items`}
            >
              <div className="overflow-x-auto">
                <table className="w-full text-[13px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 pr-3 font-semibold">Window pair</th>
                      <th className="pb-2 pr-3 font-semibold">Feature</th>
                      <th className="pb-2 pr-3 font-semibold text-right">PSI</th>
                      <th className="pb-2 pr-3 font-semibold">Status</th>
                      <th className="pb-2 pr-3 font-semibold text-right">KS Stat</th>
                      <th className="pb-2 pr-3 font-semibold text-right">Ref Mean</th>
                      <th className="pb-2 font-semibold text-right">Cur Mean</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {Object.entries(drift.comparisons).flatMap(([pair, feats]) =>
                      Object.entries(feats).map(([fname, f]) => (
                        <tr key={`${pair}-${fname}`}>
                          <td className="py-2 pr-3 text-ink2 font-mono text-[12px]">{pair}</td>
                          <td className="py-2 pr-3 font-mono text-ink">{fname}</td>
                          <td className="py-2 pr-3 text-right font-mono font-semibold">{f.psi.toFixed(4)}</td>
                          <td className="py-2 pr-3">
                            <Tag tone={f.severity === 'stable' ? 'ok' : f.severity === 'moderate' ? 'warn' : 'bad'}>
                              {f.severity}
                            </Tag>
                          </td>
                          <td className="py-2 pr-3 text-right font-mono">{f.ks_stat.toFixed(4)}</td>
                          <td className="py-2 pr-3 text-right font-mono text-ink2">{f.ref_mean.toFixed(3)}</td>
                          <td className="py-2 text-right font-mono text-ink2">{f.cur_mean.toFixed(3)}</td>
                        </tr>
                      )),
                    )}
                  </tbody>
                </table>
              </div>
              {drift.embedding_health.available && (
                <div className="mt-4 p-3.5 rounded-[9px] bg-panel border border-rule2 flex flex-wrap gap-x-8 gap-y-2 text-[12.5px] tabular">
                  <span>
                    L2 norm: <strong className="font-mono">{drift.embedding_health.norm_mean?.toFixed(4)}</strong> ±{' '}
                    <span className="font-mono">{drift.embedding_health.norm_std?.toFixed(6)}</span>
                  </span>
                  <span>
                    Random cosine:{' '}
                    <strong className="font-mono">{drift.embedding_health.random_pair_cosine_mean?.toFixed(4)}</strong>{' '}
                    (std {drift.embedding_health.random_pair_cosine_std?.toFixed(4)})
                  </span>
                  <span>
                    Collapse warning:{' '}
                    <Tag tone={drift.embedding_health.collapse_warning ? 'bad' : 'ok'}>
                      {drift.embedding_health.collapse_warning ? 'detected' : 'none'}
                    </Tag>
                  </span>
                </div>
              )}
            </Section>
          )}
        </div>

        <aside className="space-y-8">
          <Section
            title="By visitor segment"
            meta={
              sampleFirst
                ? `Cold n=${sampleFirst['n[cold_users]']?.toLocaleString()} · Warm n=${sampleFirst['n[warm_users]']?.toLocaleString()}`
                : 'NDCG@10'
            }
          >
            <div className="h-[280px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={segData} layout="vertical" margin={{ top: 4, right: 16, left: 6, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 11.5, fill: '#7A8794' }} axisLine={{ stroke: '#D2D9E0' }} />
                  <YAxis
                    type="category"
                    dataKey="policy"
                    width={105}
                    tick={{ fontSize: 12, fill: '#47566A' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    formatter={(v: number) => v.toFixed(4)}
                    contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="Cold" name="Cold users (≤3)" fill="#9BBDC4" radius={[0, 3, 3, 0]} isAnimationActive={false} />
                  <Bar dataKey="Warm" name="Warm users (>3)" fill="#0D5C6D" radius={[0, 3, 3, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Section>

          <Section title="Caution">
            <p className="text-[13.5px] text-ink2 leading-relaxed">
              Most RetailRocket visitors appear once and the median visitor has a single new positive in the test
              window, so absolute Recall and NDCG magnitudes are naturally small. Always compare rows against the
              popularity and SVD baselines on the same test window.
            </p>
          </Section>

          <Section title="Metric definitions">
            <div className="space-y-2.5 text-[12.5px] text-ink2 leading-snug">
              <p>
                <strong className="text-ink">NDCG@10</strong> rewards placing relevant items near the top of the slate,
                normalized by ideal DCG.
              </p>
              <p>
                <strong className="text-ink">Recall@K</strong> is the fraction of a user’s future unseen positives
                captured inside the top K candidates.
              </p>
              <p>
                <strong className="text-ink">Coverage@10</strong> is the share of the 150K+ catalog surfaced at least
                once across evaluated slates.
              </p>
            </div>
          </Section>
        </aside>
      </div>
    </div>
  );
}
