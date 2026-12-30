import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Kpi, PageHeader, Section, Tag } from '../components/ui';
import type { AllReportsPayload } from '../types';

function featColor(name: string): string {
  if (name.startsWith('p_')) return '#0D5C6D'; // pair
  if (name.startsWith('u_')) return '#D99A00'; // user
  return '#6E9CA6'; // item
}

export function Models({ reports }: { reports: AllReportsPayload }) {
  const tt = reports.two_tower_training || [];
  const rk = reports.ranker_training;
  const data = reports.data_report;
  const onnx = reports.onnx_export;

  const fiRows = rk
    ? Object.entries(rk.feature_importance).map(([name, val]) => ({
        name,
        splits: val,
        group: name.startsWith('p_') ? 'pair' : name.startsWith('u_') ? 'user' : 'item',
      }))
    : [];

  return (
    <div>
      <PageHeader
        title="Models"
        subtitle="Chronological window splits, PyTorch Two-Tower convergence, LightGBM LambdaRank feature importances, and ONNX Runtime FP32 parity benchmark."
      />

      <div className="space-y-10">
        {/* Chronological split timeline */}
        <Section title="Leak-free chronological splits" meta={data ? `${data.days} days total` : undefined}>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {[
              {
                name: 'Tower window',
                span: '[t_min, T1) · 60%',
                events: data?.window_events.tower,
                users: data?.window_users.tower,
                note: 'Trains Two-Tower + SVD baseline. No future events visible.',
                bg: 'bg-petrol-xl border-petrol/30',
              },
              {
                name: 'Ranker window',
                span: '[T1, T2) · 20%',
                events: data?.window_events.ranker,
                users: data?.window_users.ranker,
                note: 'Candidates come from T1 index/features so ranker never sees overfit hits.',
                bg: 'bg-saffron-light/40 border-saffron/40',
              },
              {
                name: 'Test window',
                span: '[T2, t_max] · 20%',
                events: data?.window_events.test,
                users: data?.window_users.test,
                note: 'Held-out offline ablation, click simulator, CUPED A/B, and OPE ground truth.',
                bg: 'bg-moss-light/50 border-moss/30',
              },
            ].map((w) => (
              <div key={w.name} className={`rounded-[10px] border p-4 ${w.bg}`}>
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-serif font-bold text-[19px] text-ink">{w.name}</span>
                  <span className="font-mono text-[11.5px] text-ink2">{w.span}</span>
                </div>
                <div className="mt-2 font-mono text-[13px] text-ink tabular">
                  {w.events?.toLocaleString() ?? '—'} events · {w.users?.toLocaleString() ?? '—'} users
                </div>
                <p className="text-[12.5px] text-ink2 mt-2 leading-snug">{w.note}</p>
              </div>
            ))}
          </div>
          <p className="text-[12.5px] text-ink3 mt-3">
            Automated regression test (<span className="font-mono">test_features_never_use_future_events</span>) proves
            appending arbitrary future events leaves every feature vector bit-identical.
          </p>
        </Section>

        {/* Two-Tower training charts */}
        {tt.length > 0 && (
          <Section
            title="Stage 1 — PyTorch Two-Tower training"
            meta="SparseAdam + dense Adam · 64-d L2-normalized · 25% ID dropout · logQ + 32 hard negatives"
          >
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              <div>
                <div className="text-[13.5px] font-semibold text-ink mb-2">Sampled softmax loss</div>
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={tt} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: '#47566A' }} />
                      <YAxis domain={['auto', 'auto']} tick={{ fontSize: 12, fill: '#7A8794' }} />
                      <Tooltip
                        contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 13 }}
                      />
                      <Line type="monotone" dataKey="loss" stroke="#B23A30" strokeWidth={2.5} dot={{ r: 4 }} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div>
                <div className="text-[13.5px] font-semibold text-ink mb-2">Validation Recall@100 (masked history)</div>
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={tt} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: '#47566A' }} />
                      <YAxis domain={['auto', 'auto']} tick={{ fontSize: 12, fill: '#7A8794' }} />
                      <Tooltip
                        contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 13 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="val_recall@100"
                        name="Val Recall@100"
                        stroke="#0D5C6D"
                        strokeWidth={2.5}
                        dot={{ r: 4 }}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </Section>
        )}

        {/* LightGBM feature importance */}
        {rk && (
          <Section
            title="Stage 2 — LightGBM LambdaRank feature importance"
            meta={`${rk.dataset.users.toLocaleString()} users · ${rk.dataset.rows.toLocaleString()} rows · candidate recall ${(rk.dataset.candidate_recall * 100).toFixed(2)}%`}
          >
            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_280px] gap-8">
              <div className="h-[540px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fiRows} layout="vertical" margin={{ top: 4, right: 18, left: 20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E3E8ED" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11.5, fill: '#7A8794' }} />
                    <YAxis
                      type="category"
                      dataKey="name"
                      interval={0}
                      width={136}
                      tick={{ fontSize: 11.5, fill: '#0E1A26', fontFamily: 'JetBrains Mono' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{ background: '#FAFBFC', border: '1px solid #D2D9E0', borderRadius: 8, fontSize: 12.5 }}
                    />
                    <Bar dataKey="splits" name="Tree splits" radius={[0, 3, 3, 0]} isAnimationActive={false}>
                      {fiRows.map((row) => (
                        <Cell key={row.name} fill={featColor(row.name)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="space-y-5">
                <div className="space-y-2 text-[13px]">
                  <div className="font-bold text-ink">Feature families</div>
                  <div className="flex items-center gap-2"><span className="w-3 h-3 rounded bg-[#0D5C6D]" /> Pair (retrieval score/rank, affinity, price gap)</div>
                  <div className="flex items-center gap-2"><span className="w-3 h-3 rounded bg-[#6E9CA6]" /> Item (popularity, recency, cart/buy rates)</div>
                  <div className="flex items-center gap-2"><span className="w-3 h-3 rounded bg-[#D99A00]" /> User (activity, recency, price sensitivity)</div>
                </div>
                <div className="pt-4 border-t border-rule2 space-y-2 text-[13px] tabular">
                  <div className="flex justify-between">
                    <span className="text-ink2">Val NDCG@10 (retrieval order)</span>
                    <span className="font-mono">{rk['val_ndcg@10_retrieval_order'].toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-ink2">Val NDCG@10 (LightGBM)</span>
                    <span className="font-mono font-bold text-petrol">{rk['val_ndcg@10_ranker'].toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-ink2">Groups with positive</span>
                    <span className="font-mono">{rk.val_groups_with_positive}</span>
                  </div>
                  <p className="text-[12px] text-ink3 leading-snug pt-2">{rk.note}</p>
                </div>
              </div>
            </div>
          </Section>
        )}

        {/* ONNX export parity & latency */}
        {onnx && (
          <Section
            title="ONNX Runtime export & numerical parity"
            meta={`User tower single-request CPU benchmark (${onnx.n_iters} iterations)`}
          >
            <div className="grid grid-cols-2 md:grid-cols-4 gap-6 mb-4">
              <Kpi
                value={`${onnx.speedup_p50.toFixed(2)}×`}
                label="ONNX p50 speedup"
                detail={`p95 ${onnx.speedup_p95.toFixed(2)}× faster`}
              />
              <Kpi
                value={onnx.onnxruntime_user_tower_cpu.p50_ms.toFixed(3)}
                unit="ms"
                label="ONNX Runtime p50"
                detail={`p95 ${onnx.onnxruntime_user_tower_cpu.p95_ms.toFixed(3)} ms`}
              />
              <Kpi
                value={onnx.pytorch_user_tower_cpu.p50_ms.toFixed(3)}
                unit="ms"
                label="PyTorch eager p50"
                detail={`p95 ${onnx.pytorch_user_tower_cpu.p95_ms.toFixed(3)} ms`}
                detailTone="muted"
              />
              <Kpi
                value={onnx.user_tower_max_abs_diff.toExponential(2)}
                label="Max |ONNX − PyTorch|"
                detail={`Item ${onnx.item_tower_max_abs_diff.toExponential(2)}`}
              />
            </div>
            <div className="flex items-center gap-3 text-[13px] text-ink2">
              <Tag tone={onnx.parity_ok ? 'ok' : 'bad'}>
                {onnx.parity_ok ? 'FP32 parity verified (<1e-4)' : 'Parity check failed'}
              </Tag>
              <span>
                User graph: {(onnx.user_tower_onnx_bytes / 1e6).toFixed(1)} MB · Item graph:{' '}
                {(onnx.item_tower_onnx_bytes / 1e6).toFixed(1)} MB
              </span>
            </div>
          </Section>
        )}
      </div>
    </div>
  );
}
