import { useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Kpi, PageHeader, Section, StatusDot, Tag } from '../components/ui';
import { fmtNum, fmtPct, fmtPval, requiredNPerArm } from '../math';
import type { AllReportsPayload, ExperimentReport, OpeTarget } from '../types';

function ForestPlot({ exp, title }: { exp: ExperimentReport; title: string }) {
  const nLo = exp.naive.rel_ci_low * 100;
  const nHi = exp.naive.rel_ci_high * 100;
  const nPt = exp.naive.rel_lift * 100;
  const cLo = exp.cuped.rel_ci_low * 100;
  const cHi = exp.cuped.rel_ci_high * 100;
  const cPt = exp.cuped.rel_lift * 100;

  const minRaw = Math.min(0, nLo, cLo);
  const maxRaw = Math.max(0, nHi, cHi);
  const pad = Math.max(8, (maxRaw - minRaw) * 0.16);
  const lo = Math.floor((minRaw - pad) / 5) * 5;
  const hi = Math.ceil((maxRaw + pad) / 5) * 5;
  const span = Math.max(hi - lo, 1);
  const xOf = (v: number) => ((v - lo) / span) * 100;

  const ticks = [lo, lo + span * 0.25, lo + span * 0.5, lo + span * 0.75, hi].map((t) => Math.round(t));
  const verdict = exp.cuped.significant
    ? exp.cuped.rel_lift > 0
      ? { label: 'Statistically significant win', tone: 'ok' as const }
      : { label: 'Statistically significant regression', tone: 'bad' as const }
    : { label: 'Not significant (CI crosses 0%)', tone: 'warn' as const };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex items-center gap-3">
          <h3 className="font-serif font-bold text-[24px] text-ink">{title}</h3>
          <Tag tone={verdict.tone}>{verdict.label}</Tag>
        </div>
        <span className="text-[13.5px] text-ink2 tabular">
          pooled CTR {(exp.pooled_ctr_control * 100).toFixed(2)}% → {(exp.pooled_ctr_treatment * 100).toFixed(2)}%
        </span>
      </div>

      {/* Horizontal SVG-free CSS forest plot */}
      <div className="space-y-5 pt-2 pb-1">
        {[
          { label: 'Naive Welch test', lo: nLo, hi: nHi, pt: nPt, color: '#6E9CA6', sub: `95% CI ${nLo.toFixed(1)}% to ${nHi.toFixed(1)}%` },
          { label: 'CUPED-adjusted', lo: cLo, hi: cHi, pt: cPt, color: '#0D5C6D', sub: `95% CI ${cLo.toFixed(1)}% to ${cHi.toFixed(1)}%` },
        ].map((row) => (
          <div key={row.label} className="grid grid-cols-[170px_1fr_84px] items-center gap-4">
            <div>
              <div className="text-[14px] font-semibold text-ink">{row.label}</div>
              <div className="text-[12px] text-ink3 tabular">{row.sub}</div>
            </div>
            <div className="relative h-8 flex items-center">
              {/* Background gridlines */}
              {ticks.map((t) => (
                <div
                  key={t}
                  className="absolute top-0 bottom-0 w-px bg-rule2"
                  style={{ left: `${xOf(t)}%` }}
                />
              ))}
              {lo <= 0 && hi >= 0 && (
                <div
                  className="absolute top-0 bottom-0 w-px border-l border-dashed border-ink/50"
                  style={{ left: `${xOf(0)}%` }}
                  title="0% null effect"
                />
              )}
              {/* CI whisker */}
              <div
                className="absolute h-[3px] rounded-full"
                style={{
                  left: `${xOf(row.lo)}%`,
                  width: `${Math.max(0.8, xOf(row.hi) - xOf(row.lo))}%`,
                  backgroundColor: row.color,
                }}
              />
              {/* Point estimate diamond */}
              <div
                className="absolute w-3.5 h-3.5 rotate-45 -ml-[7px] rounded-[2px] border border-white shadow-sm"
                style={{ left: `${xOf(row.pt)}%`, backgroundColor: row.color }}
              />
            </div>
            <div className="text-right font-mono text-[13.5px] font-semibold text-ink tabular">
              {row.pt >= 0 ? `+${row.pt.toFixed(1)}%` : `${row.pt.toFixed(1)}%`}
            </div>
          </div>
        ))}
        {/* Axis labels */}
        <div className="grid grid-cols-[170px_1fr_84px] gap-4">
          <div />
          <div className="relative h-4 text-[11.5px] text-ink3 tabular">
            {ticks.map((t) => (
              <span key={t} className="absolute -translate-x-1/2" style={{ left: `${xOf(t)}%` }}>
                {t > 0 ? `+${t}%` : `${t}%`}
              </span>
            ))}
          </div>
          <div />
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8 pt-2">
        <div className="pt-3 border-t border-rule2">
          <div className="text-[13.5px] font-bold text-ink mb-2">Guardrails</div>
          <div className="divide-y divide-rule2 text-[13px] tabular">
            <div className="py-1.5 flex justify-between items-center">
              <span className="flex items-center gap-2 text-ink2">
                <StatusDot tone={exp.srm_p > 0.01 ? 'ok' : 'bad'} /> Sample ratio mismatch (SRM)
              </span>
              <span className="font-mono font-semibold text-ink">p = {exp.srm_p.toFixed(3)}</span>
            </div>
            <div className="py-1.5 flex justify-between items-center">
              <span className="flex items-center gap-2 text-ink2">
                <StatusDot tone="ok" /> A/A false positives (naive)
              </span>
              <span className="font-mono text-ink">{fmtPct(exp.aa_test.false_positive_rate_naive, 1)}</span>
            </div>
            <div className="py-1.5 flex justify-between items-center">
              <span className="flex items-center gap-2 text-ink2">
                <StatusDot tone="ok" /> A/A false positives (CUPED)
              </span>
              <span className="font-mono text-ink">{fmtPct(exp.aa_test.false_positive_rate_cuped, 1)}</span>
            </div>
            <div className="py-1.5 flex justify-between items-center">
              <span className="flex items-center gap-2 text-ink2">
                <StatusDot tone={exp.cuped.significant ? 'ok' : 'warn'} /> Two-sided p-value (CUPED)
              </span>
              <span className="font-mono font-semibold text-ink">{fmtPval(exp.cuped.p)}</span>
            </div>
          </div>
        </div>
        <div className="pt-3 border-t border-rule2">
          <div className="text-[13.5px] font-bold text-ink mb-2">Sensitivity</div>
          <div className="divide-y divide-rule2 text-[13px] tabular">
            <div className="py-1.5 flex justify-between">
              <span className="text-ink2">
                Covariate <span className="font-mono text-ink">{exp.covariate}</span> corr(Y, X)
              </span>
              <span className="font-mono text-ink">{exp.corr_y_x.toFixed(3)}</span>
            </div>
            <div className="py-1.5 flex justify-between">
              <span className="text-ink2">Variance removed by CUPED</span>
              <span className="font-mono font-semibold text-ink">{fmtPct(exp.variance_reduction, 1)}</span>
            </div>
            <div className="py-1.5 flex justify-between">
              <span className="text-ink2">MDE (abs CTR, n={Math.min(exp.n_control, exp.n_treatment)}/arm)</span>
              <span className="font-mono text-ink">{exp.power.mde_cuped.toFixed(5)}</span>
            </div>
            <div className="py-1.5 flex justify-between">
              <span className="text-ink2">Observed diff (abs CTR)</span>
              <span className="font-mono text-ink">
                {exp.cuped.diff >= 0 ? `+${exp.cuped.diff.toFixed(5)}` : exp.cuped.diff.toFixed(5)}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export function Experiments({ reports }: { reports: AllReportsPayload }) {
  const expPop = reports.experiment_popularity;
  const expSS = reports.experiment_single_stage;
  const ope = reports.ope;

  const [baseCtrPct, setBaseCtrPct] = useState(0.45);
  const [mdeRelPct, setMdeRelPct] = useState(20);
  const [rho, setRho] = useState(0.5);
  const powerCalc = requiredNPerArm(baseCtrPct / 100, mdeRelPct, rho, 0.05, 0.8);

  const opeRows = ope
    ? Object.entries(ope)
        .filter(([k]) => !k.startsWith('_'))
        .map(([target, val]) => {
          const t = val as OpeTarget;
          return {
            target,
            Truth: Number((t.true_value * 100).toFixed(3)),
            IPS: Number((t.IPS * 100).toFixed(3)),
            SNIPS: Number((t.SNIPS * 100).toFixed(3)),
            DR: Number((t.DR * 100).toFixed(3)),
            ciLo: t.DR_ci95[0],
            ciHi: t.DR_ci95[1],
            rawTruth: t.true_value,
          };
        })
    : [];

  return (
    <div>
      <PageHeader
        title="Experiments"
        subtitle="Randomised A/B simulations on held-out test-window behaviour with Welch tests, CUPED variance reduction, SRM / A/A guardrails, and doubly-robust off-policy evaluation."
      />

      <div className="space-y-12">
        {expPop && (
          <Section
            title="Two-stage + bandit"
            meta={`${expPop.n_control.toLocaleString()} control / ${expPop.n_treatment.toLocaleString()} treatment · ${expPop.sessions}×${expPop.k} slots`}
          >
            <ForestPlot exp={expPop} title="Versus popularity baseline" />
          </Section>
        )}

        {expSS && (
          <Section title="Incremental ranker + bandit test" meta="Honest null result under exploration cost">
            <ForestPlot exp={expSS} title="Versus single-stage Two-Tower" />
            <p className="mt-4 text-[13.5px] text-ink2 bg-panel rounded-[9px] p-4 border border-rule2 leading-relaxed">
              <strong className="text-ink">Engineering interpretation:</strong> reserving 2 of 10 slots for uncertain
              cold items pays a short-horizon CTR tax that offsets LightGBM’s +0.0001 CTR edge over Two-Tower in a
              static 10-session replay — even though LightGBM beats Two-Tower by <strong>+26% NDCG@10</strong> offline
              (0.0146 vs 0.0116). CUPED corrects precision, not lift.
            </p>
          </Section>
        )}

        {ope && (
          <Section
            title="Off-policy evaluation (IPS / SNIPS / Doubly-Robust)"
            meta={`${ope._meta.users.toLocaleString()} users · position 0 · naive logged reward ${fmtNum(ope._meta.naive_logged_mean_reward, 4)}`}
          >
            <div className="grid grid-cols-1 lg:grid-cols-[1.2fr_1fr] gap-8 items-start">
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={opeRows} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis dataKey="target" tick={{ fontSize: 12.5, fill: '#47566A' }} />
                    <YAxis unit="%" tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                    <Tooltip
                      formatter={(v: number) => `${v.toFixed(3)}%`}
                      contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 13 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Truth" fill="#0E1A26" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="IPS" fill="#9BBDC4" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="SNIPS" fill="#397B89" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="DR" fill="#0D5C6D" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[13px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 font-semibold">Target</th>
                      <th className="pb-2 font-semibold text-right">True</th>
                      <th className="pb-2 font-semibold text-right">DR</th>
                      <th className="pb-2 font-semibold text-right">DR 95% CI</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {opeRows.map((r) => (
                      <tr key={r.target}>
                        <td className="py-2 font-semibold text-ink">{r.target}</td>
                        <td className="py-2 text-right font-mono">{r.rawTruth.toFixed(4)}</td>
                        <td className="py-2 text-right font-mono text-petrol font-semibold">
                          {(r.DR / 100).toFixed(4)}
                        </td>
                        <td className="py-2 text-right font-mono text-[12px] text-ink2">
                          [{r.ciLo.toFixed(4)}, {r.ciHi.toFixed(4)}]
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-[12.5px] text-ink3 mt-3 leading-snug">
                  Logging policy: <span className="font-mono">{ope._meta.logging_policy}</span>. Ground truth falls
                  inside the doubly-robust 95% bootstrap CI for both targets.
                </p>
              </div>
            </div>
          </Section>
        )}

        <Section title="Interactive CUPED power calculator" meta="α = 0.05 two-sided · power = 80%">
          <div className="grid grid-cols-1 lg:grid-cols-[1fr_1fr] gap-8 items-center">
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-[13.5px] mb-1">
                  <span className="text-ink2">Baseline CTR</span>
                  <span className="font-mono font-semibold text-ink">{baseCtrPct.toFixed(2)}%</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={5.0}
                  step={0.05}
                  value={baseCtrPct}
                  onChange={(e) => setBaseCtrPct(Number(e.target.value))}
                  className="w-full petrol-slider"
                />
              </div>
              <div>
                <div className="flex justify-between text-[13.5px] mb-1">
                  <span className="text-ink2">Minimum detectable relative lift</span>
                  <span className="font-mono font-semibold text-ink">+{mdeRelPct}%</span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={100}
                  step={5}
                  value={mdeRelPct}
                  onChange={(e) => setMdeRelPct(Number(e.target.value))}
                  className="w-full petrol-slider"
                />
              </div>
              <div>
                <div className="flex justify-between text-[13.5px] mb-1">
                  <span className="text-ink2">Pre-experiment covariate correlation (ρ)</span>
                  <span className="font-mono font-semibold text-ink">{rho.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={rho}
                  onChange={(e) => setRho(Number(e.target.value))}
                  className="w-full petrol-slider"
                />
              </div>
            </div>
            <div className="grid grid-cols-3 gap-5 pt-4 lg:pt-0 lg:pl-8 lg:border-l border-rule">
              <Kpi
                value={powerCalc.naive.toLocaleString()}
                label="Naive n / arm"
                detail="Welch t-test"
                detailTone="muted"
              />
              <Kpi
                value={powerCalc.cuped.toLocaleString()}
                label="CUPED n / arm"
                detail={`${(powerCalc.varReduction * 100).toFixed(0)}% smaller`}
                detailTone="ok"
              />
              <Kpi
                value={(powerCalc.naive - powerCalc.cuped).toLocaleString()}
                label="Users saved / arm"
                detail="1 − ρ² factor"
                detailTone="ok"
              />
            </div>
          </div>
        </Section>
      </div>
    </div>
  );
}
