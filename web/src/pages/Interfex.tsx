import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Kpi, PageHeader, Section, StatusDot, Tag } from '../components/ui';
import { fmtNum, fmtPct, fmtPval } from '../math';
import type { AllReportsPayload, InterfexValidationCell } from '../types';

type QuizState = {
  interact: boolean;
  sharedPool: boolean;
  cleanClusters: boolean;
  repeatUnits: boolean;
};

function recommendDesign(q: QuizState) {
  if (!q.interact && !q.sharedPool) {
    return {
      design: 'Unit-level randomisation + CUPED',
      estimator: 'Welch difference-in-means / CUPED',
      tone: 'ok' as const,
      summary: 'No cross-unit spillover or shared-resource crowding detected. Unit randomisation gives maximum statistical power (DEFF = 1.0).',
      caveat: 'Keep SRM, SMD balance, and always-valid monitoring (mSPRT) on before shipping.',
    };
  }
  if (q.cleanClusters) {
    return {
      design: 'Cluster-randomised design',
      estimator: 'Hajek cluster-level ratio + CUPED',
      tone: 'warn' as const,
      summary: 'Randomise whole communities, markets, or non-overlapping category cohorts and run cluster-robust inference.',
      caveat: 'Size the experiment with DEFF = 1 + (m − 1) · ICC, and keep ≥10 clusters per arm.',
    };
  }
  if (q.repeatUnits) {
    return {
      design: 'Switchback / time-cluster design',
      estimator: 'Period-level difference-in-means with washout',
      tone: 'warn' as const,
      summary: 'Dense graphs or shared marketplaces cannot be cut cleanly into clusters. Alternate treatment and control over time windows instead.',
      caveat: 'Discard carryover washout periods and account for autocorrelation across time blocks.',
    };
  }
  return {
    design: 'Refuse naive A/B — collect exposure / graph structure',
    estimator: 'Cluster design infeasible (bias ≈ −γ · edge cut)',
    tone: 'bad' as const,
    summary: 'Cross-unit interference is present, clusters cannot isolate it, and time-switching is unavailable. A naive unit test will systematically mislead.',
    caveat: 'Invest in graph partitioning, geo-holdouts, or exposure-mapping instrumentation before launching.',
  };
}

export function Interfex({ reports }: { reports: AllReportsPayload }) {
  const val = reports.interfex_validation;
  const rr = reports.interfex_retailrocket;

  const scenarios = useMemo(() => {
    if (!val) return [];
    return Array.from(new Set(val.validation.cells.map((c) => c.scenario)));
  }, [val]);

  const [selectedBaseline, setSelectedBaseline] = useState<'popularity' | 'single_stage'>('popularity');
  const [selectedScenario, setSelectedScenario] = useState<string>('');
  const [quiz, setQuiz] = useState<QuizState>({
    interact: true,
    sharedPool: false,
    cleanClusters: true,
    repeatUnits: true,
  });

  if (!val && !rr) {
    return (
      <div>
        <PageHeader
          title="Interfex"
          subtitle="Interference-aware experimentation engine integrated directly into Cascade RecSys."
        />
        <div className="p-6 rounded-[10px] border border-rule bg-panel text-[14px] text-ink2">
          No <span className="font-mono">interfex_validation.json</span> or{' '}
          <span className="font-mono">interfex_retailrocket.json</span> found. Run{' '}
          <span className="font-mono text-ink">python -m src.cli interfex</span> to generate them.
        </div>
      </div>
    );
  }

  const activeScenario = selectedScenario || scenarios[1] || scenarios[0] || '';
  const scenarioCells: InterfexValidationCell[] = val
    ? val.validation.cells.filter((c) => c.scenario === activeScenario)
    : [];
  const rawTruth = scenarioCells[0]?.truth ?? 0;
  const scenarioTruth = Math.abs(rawTruth) < 1e-6 ? 0 : rawTruth;

  // Peeking chart rows
  const peekNull = (val?.peeking.effects['0.0'] || {}) as Record<
    string,
    { reject_rate: number; mean_sample_fraction: number } | number
  >;
  const peekAlt = (val?.peeking.effects['0.2'] || {}) as Record<
    string,
    { reject_rate: number; mean_sample_fraction: number } | number
  >;
  const ruleNames = Object.keys(peekNull).filter((k) => !k.startsWith('_'));
  const peekRows = ruleNames.map((name) => {
    const nRow = peekNull[name] as { reject_rate: number; mean_sample_fraction: number };
    const aRow = (peekAlt[name] || { reject_rate: 0, mean_sample_fraction: 1 }) as {
      reject_rate: number;
      mean_sample_fraction: number;
    };
    const isNaive = name.toLowerCase().includes('naive');
    return {
      rule: name.replace(' (look once)', '').replace(' (always valid)', ''),
      fprPct: Number((nRow.reject_rate * 100).toFixed(1)),
      powerPct: Number((aRow.reject_rate * 100).toFixed(1)),
      samplePctNull: Number((nRow.mean_sample_fraction * 100).toFixed(0)),
      samplePctAlt: Number((aRow.mean_sample_fraction * 100).toFixed(0)),
      isNaive,
    };
  });
  const naiveFpr = peekRows.find((r) => r.isNaive)?.fprPct;
  const msprtFpr = peekRows.find((r) => r.rule.includes('mSPRT'))?.fprPct;
  const msprtPower = peekRows.find((r) => r.rule.includes('mSPRT'))?.powerPct;
  const csCovAll = Number((peekNull['_confidence_sequence_covers_at_all_looks'] ?? 0) as number);

  // RetailRocket monitor data
  const rrExp = rr?.experiments[selectedBaseline];
  const monitorData = (rrExp?.monitor || []).map((p) => ({
    look: `L${p.look} (${p.n.toLocaleString()})`,
    n: p.n,
    estPct: Number((p.estimate * 100).toFixed(4)),
    loPct: Number((p.ci_low * 100).toFixed(4)),
    hiPct: Number((p.ci_high * 100).toFixed(4)),
    p: p.always_valid_p,
    canStop: p.can_stop,
  }));
  const firstStop = rrExp?.monitor.find((m) => m.can_stop);

  // Cluster sweep data (plot viable multi-cluster partitions only so 1-cluster edge_cut=0 doesn't loop back to x=0)
  const sweepData = (val?.cluster_sweep.rows || [])
    .filter((r) => r.viable)
    .map((r) => ({
      cutPct: Number((r.edge_cut * 100).toFixed(1)),
      clusterBias: r.cluster_bias !== undefined ? Number(r.cluster_bias.toFixed(4)) : null,
      unitBias: Number(r.unit_bias.toFixed(4)),
      theoryBias: Number(r.theory_bias_neg_gamma_cut.toFixed(4)),
      clusters: r.clusters,
      purity: r.purity,
      coverage: r.cluster_coverage,
      viable: r.viable,
    }));
  const infeasibleRow = val?.cluster_sweep.rows.find((r) => !r.viable);

  // Marketplace S2 unit vs cluster highlight for KPI
  const s2Cells = val?.validation.cells.filter((c) => c.scenario.includes('S2')) || [];
  const s2Unit = s2Cells.find((c) => c.design === 'unit-level' && c.estimator === 'difference in means');
  const s2Cluster = s2Cells.find((c) => c.design.includes('cluster') && c.estimator === 'cluster-level ratio');

  const audit = rr?.cluster_audit;
  const quizRec = recommendDesign(quiz);

  return (
    <div>
      <PageHeader
        title="Interfex"
        subtitle="Interference-aware experimentation engine powering Cascade RecSys's A/B math: exact ground-truth validation (S0–S3), cluster-quality refusals, always-valid sequential monitoring (mSPRT), and RetailRocket ICC / DEFF diagnostics."
      />

      <div className="space-y-12">
        {/* KPI Row */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-6 pt-5 border-t border-rule">
          <Kpi
            value={naiveFpr !== undefined ? `${naiveFpr.toFixed(1)}%` : '—'}
            label="Naive peeking FPR (10 looks)"
            detail={msprtFpr !== undefined ? `mSPRT holds ${msprtFpr.toFixed(1)}% (≤5% target)` : undefined}
            detailTone="bad"
          />
          <Kpi
            value={s2Unit ? `+${s2Unit.mean_estimate.toFixed(3)}` : '—'}
            label="S2 scarce-supply naive 'lift'"
            detail={
              s2Cluster
                ? `Truth 0.000 · segment design ${s2Cluster.mean_estimate >= 0 ? '+' : ''}${s2Cluster.mean_estimate.toFixed(3)}`
                : 'Marketplace cannibalisation'
            }
            detailTone="warn"
          />
          <Kpi
            value={audit?.available && audit.deff_outcome_ctr !== undefined ? `${audit.deff_outcome_ctr.toFixed(2)}×` : '—'}
            label="RetailRocket category DEFF"
            detail={
              audit?.available && audit.icc_outcome_ctr !== undefined
                ? `ICC ${audit.icc_outcome_ctr.toFixed(4)} across ${audit.n_clusters} categories`
                : 'Unit randomisation valid'
            }
            detailTone={audit?.deff_outcome_ctr && audit.deff_outcome_ctr > 2 ? 'warn' : 'ok'}
          />
          <Kpi
            value={csCovAll > 0 ? fmtPct(csCovAll, 1) : '—'}
            label="Simultaneous CS coverage"
            detail={msprtPower !== undefined ? `All 10 looks · mSPRT power ${msprtPower.toFixed(1)}%` : undefined}
            detailTone="ok"
          />
        </div>

        {/* 1. RetailRocket Always-Valid Sequential Monitor */}
        {rr && rrExp && (
          <Section
            title="Always-valid sequential monitor (RetailRocket)"
            meta={`${rrExp.n_users.toLocaleString()} users · ${rr.looks} arrival-ordered checkpoints · CUPED pre_ctr`}
          >
            <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
              <div className="inline-flex rounded-[9px] border border-rule p-0.5 bg-panel">
                {(['popularity', 'single_stage'] as const).map((b) => (
                  <button
                    key={b}
                    onClick={() => setSelectedBaseline(b)}
                    className={`px-3.5 py-1.5 rounded-[7px] text-[13px] font-semibold transition-colors ${
                      selectedBaseline === b ? 'bg-paper text-ink shadow-sm' : 'text-ink2 hover:text-ink'
                    }`}
                  >
                    vs {b === 'popularity' ? 'Popularity' : 'Single-Stage Two-Tower'}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2 text-[13px]">
                {firstStop ? (
                  <Tag tone="ok">
                    Safe early stop at Look {firstStop.look} (n={firstStop.n.toLocaleString()}, p={fmtPval(firstStop.always_valid_p)})
                  </Tag>
                ) : (
                  <Tag tone="warn">Do not stop — 0% stays inside the confidence sequence across all looks</Tag>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-[1.35fr_1fr] gap-8 items-start">
              <div className="h-[290px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={monitorData} margin={{ top: 10, right: 16, left: -6, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis
                      dataKey="look"
                      tick={{ fontSize: 11.5, fill: '#47566A' }}
                      angle={-15}
                      textAnchor="end"
                      interval={0}
                    />
                    <YAxis unit="%" tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                    <ReferenceLine y={0} stroke="#0E1A26" strokeDasharray="4 4" />
                    <Tooltip
                      formatter={(v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(4)}%`}
                      contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12, paddingTop: 10 }} />
                    <Line
                      type="monotone"
                      dataKey="hiPct"
                      name="CS upper bound"
                      stroke="#6E9CA6"
                      strokeDasharray="4 3"
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="loPct"
                      name="CS lower bound"
                      stroke="#6E9CA6"
                      strokeDasharray="4 3"
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="estPct"
                      name="CUPED running Δ CTR"
                      stroke="#0D5C6D"
                      strokeWidth={2.5}
                      dot={{ r: 4, fill: '#0D5C6D' }}
                      isAnimationActive={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[12.5px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 font-semibold">Look</th>
                      <th className="pb-2 font-semibold text-right">n</th>
                      <th className="pb-2 font-semibold text-right">Δ CTR</th>
                      <th className="pb-2 font-semibold text-right">Always-valid p</th>
                      <th className="pb-2 font-semibold text-right">Stop?</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {rrExp.monitor.map((row) => (
                      <tr key={row.look}>
                        <td className="py-1.5 font-semibold text-ink">L{row.look}</td>
                        <td className="py-1.5 text-right font-mono text-ink2">{row.n.toLocaleString()}</td>
                        <td className="py-1.5 text-right font-mono text-ink">
                          {row.estimate >= 0 ? `+${(row.estimate * 100).toFixed(3)}%` : `${(row.estimate * 100).toFixed(3)}%`}
                        </td>
                        <td className="py-1.5 text-right font-mono">{fmtPval(row.always_valid_p)}</td>
                        <td className="py-1.5 text-right">
                          {row.can_stop ? <Tag tone="ok">Yes</Tag> : <Tag tone="neutral">Hold</Tag>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Section>
        )}

        {/* 2. Peeking Study */}
        {val && (
          <Section
            title="Stopping rules: why peeking breaks A/B tests"
            meta={`${val.peeking.looks} looks · planned n=${val.peeking.n_per_arm_planned.toLocaleString()}/arm · δ=${val.peeking.delta_plan}`}
          >
            <div className="grid grid-cols-1 lg:grid-cols-[1.2fr_1fr] gap-8 items-start">
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={peekRows} margin={{ top: 10, right: 52, left: -12, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis dataKey="rule" tick={{ fontSize: 11.5, fill: '#47566A' }} interval={0} />
                    <YAxis unit="%" tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                    <ReferenceLine
                      y={5}
                      stroke="#9E2A2B"
                      strokeDasharray="4 4"
                      label={{ value: 'α = 5%', fill: '#9E2A2B', fontSize: 11, position: 'right' }}
                    />
                    <Tooltip
                      formatter={(v: number) => `${v.toFixed(1)}%`}
                      contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="fprPct" name="FPR (δ = 0)" fill="#0D5C6D" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                      {peekRows.map((d) => (
                        <Cell key={d.rule} fill={d.isNaive ? '#9E2A2B' : '#0D5C6D'} />
                      ))}
                    </Bar>
                    <Bar dataKey="powerPct" name="Power (δ = 0.2)" fill="#2F7A4C" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[13px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 font-semibold">Rule</th>
                      <th className="pb-2 font-semibold text-right">FPR (δ=0)</th>
                      <th className="pb-2 font-semibold text-right">Power (δ=0.2)</th>
                      <th className="pb-2 font-semibold text-right">Mean n (δ=0.2)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {peekRows.map((r) => (
                      <tr key={r.rule}>
                        <td className="py-2 font-semibold text-ink">
                          {r.rule} {r.isNaive && <Tag tone="bad">Invalid</Tag>}
                        </td>
                        <td className={`py-2 text-right font-mono ${r.isNaive ? 'text-madder font-bold' : 'text-ink'}`}>
                          {r.fprPct.toFixed(1)}%
                        </td>
                        <td className="py-2 text-right font-mono text-ink">{r.powerPct.toFixed(1)}%</td>
                        <td className="py-2 text-right font-mono text-ink2">{r.samplePctAlt}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-[12.5px] text-ink3 mt-3 leading-snug">
                  <strong>Honest cost of anytime validity:</strong> mSPRT holds false positives well below 5% even with
                  unlimited peeking, but pays a power penalty ({msprtPower?.toFixed(1)}% vs ~80% planned) when sample
                  size is capped. Use O’Brien-Fleming when looks can be fixed in advance.
                </p>
              </div>
            </div>
          </Section>
        )}

        {/* 3. 4-World Interference Validation Lab */}
        {val && (
          <Section
            title="Four-world Monte Carlo validation (exact global effect)"
            meta={`${val.validation.replicates} replicates / cell · exact ground truth`}
          >
            <div className="flex flex-wrap gap-2 mb-5">
              {scenarios.map((s) => (
                <button
                  key={s}
                  onClick={() => setSelectedScenario(s)}
                  className={`px-3 py-1.5 rounded-[7px] text-[13px] font-semibold border transition-colors ${
                    activeScenario === s
                      ? 'bg-petrol text-white border-petrol'
                      : 'bg-paper text-ink2 border-rule hover:bg-panel'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-[1.15fr_1fr] gap-8 items-start">
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={scenarioCells.map((c) => ({
                      label: `${c.design === 'unit-level' ? 'Unit' : c.design.includes('oracle') ? 'Oracle Clu' : c.design.includes('label') ? 'LP Clu' : 'Segment'}: ${c.estimator.replace('difference in means', 'DiM').replace('cluster-level ratio', 'Ratio').replace('exposure regression', 'Exposure')}`,
                      est: Number(c.mean_estimate.toFixed(4)),
                      invalid:
                        activeScenario.includes('S1') && c.design === 'unit-level' && !c.estimator.includes('exposure')
                          ? true
                          : activeScenario.includes('S2') && c.design === 'unit-level',
                    }))}
                    margin={{ top: 10, right: 20, left: -6, bottom: 28 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis dataKey="label" tick={{ fontSize: 10.5, fill: '#47566A' }} angle={-18} textAnchor="end" interval={0} />
                    <YAxis tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                    <ReferenceLine
                      y={scenarioTruth}
                      stroke="#2F7A4C"
                      strokeWidth={2}
                      strokeDasharray="5 3"
                      label={{
                        value: `Truth ${scenarioTruth.toFixed(3)}`,
                        fill: '#2F7A4C',
                        fontSize: 11,
                        position: scenarioTruth === 0 ? 'insideBottomRight' : 'insideTopRight',
                        dy: scenarioTruth === 0 ? -4 : 0,
                      }}
                    />
                    <Tooltip
                      contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                    />
                    <Bar dataKey="est" name="Mean estimate" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                      {scenarioCells.map((c, idx) => {
                        const bad =
                          (activeScenario.includes('S1') && c.design === 'unit-level' && !c.estimator.includes('exposure')) ||
                          (activeScenario.includes('S2') && c.design === 'unit-level');
                        return <Cell key={idx} fill={bad ? '#9E2A2B' : '#0D5C6D'} />;
                      })}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[12.5px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 font-semibold">Design / Estimator</th>
                      <th className="pb-2 font-semibold text-right">Bias</th>
                      <th className="pb-2 font-semibold text-right">RMSE</th>
                      <th className="pb-2 font-semibold text-right">SE / SD</th>
                      <th className="pb-2 font-semibold text-right">95% Cov</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {scenarioCells.map((c, i) => {
                      const ratio = c.sd_estimate > 0 ? c.mean_se / c.sd_estimate : 1;
                      return (
                        <tr key={i}>
                          <td className="py-1.5 text-ink">
                            <div className="font-semibold">{c.estimator}</div>
                            <div className="text-[11px] text-ink3">{c.design}</div>
                          </td>
                          <td className={`py-1.5 text-right font-mono ${Math.abs(c.bias) > 0.08 ? 'text-madder font-bold' : 'text-ink'}`}>
                            {c.bias >= 0 ? `+${c.bias.toFixed(3)}` : c.bias.toFixed(3)}
                          </td>
                          <td className="py-1.5 text-right font-mono text-ink2">{c.rmse.toFixed(3)}</td>
                          <td className={`py-1.5 text-right font-mono ${ratio < 0.85 ? 'text-saffron-dark font-semibold' : 'text-ink2'}`}>
                            {ratio.toFixed(2)}
                          </td>
                          <td className={`py-1.5 text-right font-mono font-semibold ${c.coverage < 0.85 ? 'text-madder' : 'text-moss'}`}>
                            {fmtPct(c.coverage, 1)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </Section>
        )}

        {/* 4. Cluster-Quality Sweep */}
        {val && (
          <Section
            title="Cluster-quality sweep: bias vs edge cut"
            meta={`γ = ${val.cluster_sweep.gamma} · ${val.cluster_sweep.replicates} reps / graph · label propagation`}
          >
            <div className="grid grid-cols-1 lg:grid-cols-[1.25fr_1fr] gap-8 items-start">
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={sweepData} margin={{ top: 10, right: 16, left: 6, bottom: 26 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" vertical={false} />
                    <XAxis
                      dataKey="cutPct"
                      unit="%"
                      tickMargin={6}
                      tick={{ fontSize: 12, fill: '#47566A' }}
                      label={{ value: 'Cross-cluster edge cut', position: 'insideBottom', offset: -12, fontSize: 11.5, fill: '#7A8794' }}
                    />
                    <YAxis tick={{ fontSize: 12, fill: '#7A8794' }} axisLine={false} tickLine={false} />
                    <ReferenceLine y={0} stroke="#0E1A26" strokeDasharray="3 3" />
                    <Tooltip
                      contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12, paddingTop: 18 }} />
                    <Line
                      type="monotone"
                      dataKey="theoryBias"
                      name="Theory (−γ · edge cut)"
                      stroke="#9A6B00"
                      strokeDasharray="5 4"
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="clusterBias"
                      name="Cluster ratio + CUPED bias"
                      stroke="#0D5C6D"
                      strokeWidth={2.5}
                      dot={{ r: 4 }}
                      connectNulls={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="unitBias"
                      name="Unit DiM bias"
                      stroke="#9E2A2B"
                      strokeDasharray="3 3"
                      dot={{ r: 3 }}
                      isAnimationActive={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
              <div className="space-y-3">
                {infeasibleRow && (
                  <div className="p-3.5 rounded-[9px] border border-[#E6B8B3] bg-madder-light/60 text-[13px] text-madder leading-snug">
                    <strong>Built-in refusal triggered:</strong> at <span className="font-mono">p_out = {infeasibleRow.p_out}</span>, label propagation collapses to{' '}
                    <strong>{infeasibleRow.clusters} cluster{infeasibleRow.clusters === 1 ? '' : 's'}</strong> (<span className="font-mono">viable = false</span>). Interfex refuses cluster randomisation instead of silently returning a bad test.
                  </div>
                )}
                <table className="w-full text-[12.5px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 font-semibold">Edge cut</th>
                      <th className="pb-2 font-semibold text-right">Clusters</th>
                      <th className="pb-2 font-semibold text-right">Clu bias</th>
                      <th className="pb-2 font-semibold text-right">Theory</th>
                      <th className="pb-2 font-semibold text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {val.cluster_sweep.rows.map((r) => (
                      <tr key={r.p_out}>
                        <td className="py-1.5 font-mono">{(r.edge_cut * 100).toFixed(1)}%</td>
                        <td className="py-1.5 text-right font-mono text-ink2">{r.clusters}</td>
                        <td className="py-1.5 text-right font-mono">
                          {r.viable && r.cluster_bias !== undefined ? r.cluster_bias.toFixed(3) : '—'}
                        </td>
                        <td className="py-1.5 text-right font-mono text-saffron-dark">
                          {r.theory_bias_neg_gamma_cut.toFixed(3)}
                        </td>
                        <td className="py-1.5 text-right">
                          {r.viable ? <Tag tone="ok">Viable</Tag> : <Tag tone="bad">Refused</Tag>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Section>
        )}

        {/* 5. RetailRocket Interference Audit + Multiple Testing */}
        {rr && (
          <Section
            title="RetailRocket interference audit & multiple testing"
            meta={`m = ${rr.multiple_testing.m} comparisons · Bonferroni / Holm / Benjamini-Hochberg`}
          >
            <div className="grid grid-cols-1 lg:grid-cols-[1fr_1.35fr] gap-8 items-start">
              <div className="space-y-4">
                <div className="p-4 rounded-[10px] border border-rule bg-panel space-y-2.5 text-[13px] tabular">
                  <div className="font-bold text-ink text-[14px]">Category-cluster sizing audit</div>
                  {audit?.available ? (
                    <>
                      <div className="flex justify-between">
                        <span className="text-ink2">Users / clusters (≥5 users)</span>
                        <span className="font-mono font-semibold text-ink">
                          {audit.n_users?.toLocaleString()} / {audit.n_clusters}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-ink2">Mean cluster size (m)</span>
                        <span className="font-mono text-ink">{fmtNum(audit.mean_cluster_size, 1)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-ink2">Outcome CTR ICC</span>
                        <span className="font-mono text-ink">{fmtNum(audit.icc_outcome_ctr, 5)}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-ink2">Design effect (DEFF)</span>
                        <span className="font-mono font-semibold text-petrol">
                          {fmtNum(audit.deff_outcome_ctr, 3)}×
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-ink2">Effective sample size</span>
                        <span className="font-mono text-ink">
                          {Math.round(audit.effective_n_outcome || 0).toLocaleString()}
                        </span>
                      </div>
                      {audit.aa_cluster_analysis && (
                        <div className="pt-2 border-t border-rule2 flex justify-between items-center">
                          <span className="text-ink2 flex items-center gap-1.5">
                            <StatusDot tone={audit.aa_cluster_analysis.primary.p >= 0.05 ? 'ok' : 'warn'} />
                            Cluster A/A (pre_ctr, true Δ=0)
                          </span>
                          <span className="font-mono text-ink">
                            p = {fmtPval(audit.aa_cluster_analysis.primary.p)}
                          </span>
                        </div>
                      )}
                      <p className="text-[12px] text-ink3 pt-1 leading-snug">{audit.note}</p>
                    </>
                  ) : (
                    <p className="text-ink2">{audit?.reason || 'Not available'}</p>
                  )}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-[12.5px] tabular">
                  <thead>
                    <tr className="text-left text-ink2 border-b border-rule">
                      <th className="pb-2 font-semibold">Comparison</th>
                      <th className="pb-2 font-semibold text-right">n</th>
                      <th className="pb-2 font-semibold text-right">Δ CTR</th>
                      <th className="pb-2 font-semibold text-right">Raw p</th>
                      <th className="pb-2 font-semibold text-right">BH (FDR)</th>
                      <th className="pb-2 font-semibold text-right">Holm</th>
                      <th className="pb-2 font-semibold text-right">Bonf.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule2">
                    {rr.multiple_testing.tests.map((t) => (
                      <tr key={t.name}>
                        <td className="py-2 font-semibold text-ink">{t.name}</td>
                        <td className="py-2 text-right font-mono text-ink2">{t.n.toLocaleString()}</td>
                        <td className="py-2 text-right font-mono text-ink">
                          {t.est >= 0 ? `+${(t.est * 100).toFixed(3)}%` : `${(t.est * 100).toFixed(3)}%`}
                        </td>
                        <td className="py-2 text-right font-mono">{fmtPval(t.p_raw)}</td>
                        <td className={`py-2 text-right font-mono font-semibold ${t.sig_bh ? 'text-moss' : 'text-ink2'}`}>
                          {fmtPval(t.p_bh)}
                        </td>
                        <td className="py-2 text-right font-mono text-ink2">{fmtPval(t.p_holm)}</td>
                        <td className="py-2 text-right font-mono text-ink2">{fmtPval(t.p_bonferroni)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Section>
        )}

        {/* 6. Interactive Interference Design Decision Tool */}
        <Section title="Interactive interference design selector" meta="Interfex decision protocol">
          <div className="grid grid-cols-1 lg:grid-cols-[1fr_1.15fr] gap-8 items-start">
            <div className="space-y-3">
              {[
                {
                  key: 'interact' as const,
                  label: 'Do treated users directly influence control users (social / referral / feeds)?',
                },
                {
                  key: 'sharedPool' as const,
                  label: 'Do units compete for a scarce shared pool (inventory, drivers, ad budget)?',
                },
                {
                  key: 'cleanClusters' as const,
                  label: 'Can units be grouped into ≥10 weakly coupled clusters (low edge cut)?',
                },
                {
                  key: 'repeatUnits' as const,
                  label: 'Do units return repeatedly across time windows (switchback feasible)?',
                },
              ].map((item) => (
                <label
                  key={item.key}
                  className="flex items-start justify-between gap-4 p-3 rounded-[9px] border border-rule bg-paper cursor-pointer hover:bg-panel/60"
                >
                  <span className="text-[13.5px] text-ink leading-snug">{item.label}</span>
                  <input
                    type="checkbox"
                    checked={quiz[item.key]}
                    onChange={(e) => setQuiz((prev) => ({ ...prev, [item.key]: e.target.checked }))}
                    className="mt-0.5 w-4 h-4 accent-[#0D5C6D] shrink-0"
                  />
                </label>
              ))}
            </div>
            <div className="p-5 rounded-[10px] border border-rule bg-panel space-y-3">
              <div className="flex items-center gap-2">
                <Tag tone={quizRec.tone}>Recommended Design</Tag>
              </div>
              <div className="font-serif font-bold text-[24px] text-ink leading-tight">{quizRec.design}</div>
              <div className="text-[13.5px] font-mono text-petrol font-semibold">{quizRec.estimator}</div>
              <p className="text-[13.5px] text-ink2 leading-relaxed">{quizRec.summary}</p>
              <p className="text-[12.5px] text-ink3 pt-2 border-t border-rule2 leading-snug">{quizRec.caveat}</p>
            </div>
          </div>
        </Section>
      </div>
    </div>
  );
}
