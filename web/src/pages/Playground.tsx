import { Check, Copy, MousePointerClick, Shuffle, Sparkles } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { api } from '../api';
import { Button, LoadingBlock, PageHeader, Section, Tag, Toggle } from '../components/ui';
import { fmtNum } from '../math';
import type { BanditStats, CompareResponse, RecommendResponse, SlateItem, UserContext } from '../types';

export function Playground({ onToast }: { onToast: (msg: string) => void }) {
  const [sampleUsers, setSampleUsers] = useState<number[]>([]);
  const [uidInput, setUidInput] = useState<string>('');
  const [k, setK] = useState(10);
  const [explore, setExplore] = useState(true);
  const [useCache, setUseCache] = useState(false);

  const [slate, setSlate] = useState<RecommendResponse | null>(null);
  const [ctx, setCtx] = useState<UserContext | null>(null);
  const [selectedPos, setSelectedPos] = useState<number>(0);
  const [slotStats, setSlotStats] = useState<BanditStats | null>(null);
  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchAll = useCallback(
    async (userId: number, kVal = k, expVal = explore, cacheVal = useCache) => {
      setLoading(true);
      setError(null);
      try {
        const [rec, uctx] = await Promise.all([
          api.recommend({ user_id: userId, k: kVal, explore: expVal, use_cache: cacheVal }),
          api.userContext(userId),
        ]);
        setSlate(rec);
        setCtx(uctx);
        const firstExplore = rec.items.findIndex((i) => i.source === 'explore');
        const nextPos = firstExplore >= 0 ? firstExplore : 0;
        setSelectedPos(nextPos);
        if (rec.items[nextPos]) {
          api.banditItem(rec.items[nextPos].item_id).then(setSlotStats).catch(() => setSlotStats(null));
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [k, explore, useCache],
  );

  useEffect(() => {
    api
      .sampleUsers(40)
      .then(({ user_ids }) => {
        setSampleUsers(user_ids);
        if (user_ids.length > 0) {
          const initial = user_ids[0];
          setUidInput(String(initial));
          fetchAll(initial, 10, true, false);
        }
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectedItem: SlateItem | undefined = slate?.items[selectedPos];

  useEffect(() => {
    if (!selectedItem) return;
    api.banditItem(selectedItem.item_id).then(setSlotStats).catch(() => setSlotStats(null));
  }, [selectedItem?.item_id]);

  const runCompare = async () => {
    const uid = Number(uidInput);
    if (!Number.isFinite(uid)) return;
    setComparing(true);
    try {
      setCompare(await api.compare({ user_id: uid, k }));
    } catch (e) {
      onToast(`Compare failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setComparing(false);
    }
  };

  const simulateClick = async (item: SlateItem) => {
    const uid = Number(uidInput);
    try {
      const fb = await api.feedback({ user_id: uid, item_id: item.item_id, clicked: true });
      const stats = await api.banditItem(item.item_id);
      setSlotStats(stats);
      onToast(`Click recorded on item ${fb.item_id} (${fb.clicks}/${fb.impressions}, mean ${(stats.mean * 100).toFixed(2)}%)`);
    } catch (e) {
      onToast(`Feedback error: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const copyCurl = () => {
    const payload = JSON.stringify({ user_id: Number(uidInput) || 0, k, explore, use_cache: useCache });
    const cmd = `curl -s -X POST http://localhost:8000/recommend -H 'Content-Type: application/json' -d '${payload}'`;
    navigator.clipboard.writeText(cmd).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    });
  };

  const randomize = () => {
    if (sampleUsers.length === 0) return;
    const next = sampleUsers[Math.floor(Math.random() * sampleUsers.length)];
    setUidInput(String(next));
    setCompare(null);
    fetchAll(next);
  };

  const timings = slate?.timings_ms || {};
  const totalMs = Math.max(timings.total_ms || 0, 0.001);
  const timingRows = [
    { key: 'cache_ms', label: 'Cache', color: '#7A8794' },
    { key: 'retrieval_ms', label: 'Retrieval', color: '#0D5C6D' },
    { key: 'rank_ms', label: 'Ranking', color: '#397B89' },
    { key: 'bandit_ms', label: 'Bandit slate', color: '#D99A00' },
  ].filter((r) => timings[r.key] !== undefined);

  return (
    <div>
      <PageHeader
        title="Playground"
        subtitle="Request a live slate for any RetailRocket visitor, inspect why every slot was placed, fire real click feedback, and compare policies side by side."
        actions={
          <>
            <Button onClick={copyCurl}>
              {copied ? <Check className="w-4 h-4 text-moss" /> : <Copy className="w-4 h-4" />}
              {copied ? 'Copied curl' : 'Copy request as curl'}
            </Button>
            <Button
              variant="primary"
              onClick={() => {
                const uid = Number(uidInput);
                if (Number.isFinite(uid)) fetchAll(uid);
              }}
              disabled={loading}
            >
              <Sparkles className="w-4 h-4" />
              Recommend
            </Button>
          </>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[290px_minmax(0,1fr)] gap-10">
        {/* Left control sidebar */}
        <aside className="space-y-6">
          <div>
            <div className="text-[13px] font-semibold text-ink2 mb-1.5">Visitor ID</div>
            <div className="flex items-center gap-2">
              <div className="flex-1 h-10 border border-rule rounded-[9px] bg-white px-3 flex items-center justify-between gap-2 focus-within:border-petrol">
                <input
                  id="visitor-id"
                  name="visitor-id"
                  value={uidInput}
                  onChange={(e) => setUidInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && Number.isFinite(Number(uidInput))) fetchAll(Number(uidInput));
                  }}
                  className="font-mono text-[14px] text-ink w-full outline-none bg-transparent"
                  aria-label="Visitor ID"
                />
                <span className="text-[11.5px] text-ink3 shrink-0">
                  {ctx?.has_history ? 'has history' : 'cold'}
                </span>
              </div>
              <Button size="sm" onClick={randomize} title="Random visitor with history" className="h-10 px-2.5">
                <Shuffle className="w-4 h-4" />
              </Button>
            </div>
          </div>

          <div className="space-y-1">
            <Toggle checked={explore} onChange={setExplore} label="Thompson exploration" />
            <Toggle checked={useCache} onChange={setUseCache} label="Use cached ranked list" />
            <div className="pt-2">
              <div className="flex items-center justify-between text-[14px] mb-2">
                <span className="font-medium text-ink">Slots (k)</span>
                <span className="font-mono font-semibold text-ink tabular">{k}</span>
              </div>
              <input
                id="slots-slider"
                name="slots-slider"
                type="range"
                min={5}
                max={20}
                value={k}
                onChange={(e) => setK(Number(e.target.value))}
                className="w-full petrol-slider"
              />
            </div>
          </div>

          <Section title="Recent history" meta={ctx?.has_history ? `${ctx.n_events} events` : '0 events'}>
            {!ctx || !ctx.has_history ? (
              <p className="text-[13px] text-ink3 leading-relaxed">
                Cold visitor (no events before T2). Serving falls back cleanly to recency-weighted popularity.
              </p>
            ) : (
              <div className="divide-y divide-rule2 max-h-[300px] overflow-y-auto pr-1">
                {ctx.history.slice(0, 12).map((h, i) => (
                  <div key={`${h.item_id}-${i}`} className="py-2 flex items-center justify-between gap-2 text-[13px]">
                    <span className="font-mono text-ink">item {h.item_id}</span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <Tag tone="neutral">{h.category_id >= 0 ? `cat ${h.category_id}` : 'no cat'}</Tag>
                      {h.is_cold && <Tag tone="cold">cold</Tag>}
                    </div>
                  </div>
                ))}
              </div>
            )}
            {ctx?.has_history && (
              <div className="mt-3 pt-3 border-t border-rule2 grid grid-cols-2 gap-2 text-[12px] text-ink2 tabular">
                <div>Distinct seen: <strong className="text-ink">{ctx.n_seen}</strong></div>
                <div>Purchases: <strong className="text-ink">{ctx.n_buy ?? 0}</strong></div>
                <div>Recency: <strong className="text-ink">{ctx.recency_days?.toFixed(1) ?? '—'}d</strong></div>
                <div>Mean tier: <strong className="text-ink">{ctx.mean_price_tier?.toFixed(1) ?? '—'}</strong></div>
              </div>
            )}
          </Section>
        </aside>

        {/* Right live slate & diagnostics */}
        <div className="space-y-8 min-w-0">
          {error && <div className="p-3 rounded-[9px] bg-madder-light text-madder text-[13.5px]">{error}</div>}
          {loading && !slate && <LoadingBlock label="Serving live recommendation slate…" />}

          {slate && (
            <>
              <Section
                title={`Slate for visitor ${slate.user_id}`}
                meta={`source ${slate.source} · ${slate.cache_hit ? 'cache hit' : 'cache miss'} · model ${slate.model_version}`}
              >
                <div className="grid grid-cols-5 sm:grid-cols-10 gap-2.5">
                  {slate.items.map((item) => {
                    const isSel = item.position === selectedPos;
                    const isExp = item.source === 'explore';
                    const exam = 1 / Math.log2(item.position + 2);
                    return (
                      <button
                        key={`${item.position}-${item.item_id}`}
                        type="button"
                        onClick={() => setSelectedPos(item.position)}
                        className={`group text-left flex flex-col items-center focus:outline-none ${loading ? 'opacity-60' : ''}`}
                      >
                        <div
                          className={`w-full aspect-square rounded-[10px] border-2 flex flex-col items-center justify-center p-1 transition-all ${
                            isExp
                              ? isSel
                                ? 'border-saffron bg-saffron-light/60 shadow-sm'
                                : 'border-saffron/80 bg-saffron-light/25 hover:bg-saffron-light/50'
                              : isSel
                                ? 'border-petrol bg-petrol-xl shadow-sm'
                                : 'border-rule2 bg-panel hover:border-petrol/40'
                          }`}
                        >
                          <span className="font-mono text-[10.5px] font-medium text-ink truncate max-w-full">
                            {item.item_id}
                          </span>
                          <span className="text-[10px] text-ink3 mt-0.5 tabular">
                            c{item.category_id >= 0 ? item.category_id : '?'}
                          </span>
                          {item.is_cold && (
                            <span className="mt-1 px-1 rounded bg-[#E4E9F2] text-[#3C4C6A] text-[9px] font-bold">
                              COLD
                            </span>
                          )}
                        </div>
                        <span
                          className={`mt-1.5 text-[11.5px] font-semibold tabular ${
                            isExp ? 'text-saffron-dark' : isSel ? 'text-petrol' : 'text-ink2'
                          }`}
                        >
                          {isExp ? 'explore' : item.position + 1}
                        </span>
                        {/* Position-bias examination bar: 1 / log2(pos + 2) */}
                        <div className="mt-1 w-full h-11 flex items-end justify-center">
                          <div
                            className={`w-5 rounded-t-[3px] transition-all ${
                              isExp ? 'bg-saffron' : isSel ? 'bg-petrol' : 'bg-petrol/45 group-hover:bg-petrol/75'
                            }`}
                            style={{ height: `${Math.round(exam * 100)}%` }}
                            title={`Examination weight: ${exam.toFixed(3)}`}
                          />
                        </div>
                      </button>
                    );
                  })}
                </div>
                <p className="text-[12.5px] text-ink3 mt-3">
                  Bar height shows position examination weight <span className="font-mono">1 / log2(pos + 2)</span>.
                  Click any slot to inspect its exact score, category prior, and live Beta posterior — saffron slots are
                  drawn after cache by Thompson Sampling.
                </p>
              </Section>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-7">
                {/* Why slot N */}
                <Section
                  title={selectedItem ? `Why slot ${selectedItem.position + 1}` : 'Slot details'}
                  meta={selectedItem ? `item ${selectedItem.item_id}` : undefined}
                >
                  {selectedItem && (
                    <div className="space-y-3 text-[13.5px]">
                      <div className="flex items-center gap-2 flex-wrap">
                        <Tag tone={selectedItem.source === 'explore' ? 'explore' : 'exploit'}>
                          {selectedItem.source}
                        </Tag>
                        {selectedItem.is_cold && <Tag tone="cold">cold item</Tag>}
                        <Tag tone="neutral">
                          {selectedItem.category_id >= 0 ? `cat ${selectedItem.category_id}` : 'unknown cat'}
                        </Tag>
                      </div>
                      <p className="text-ink2 leading-snug">
                        {selectedItem.source === 'explore'
                          ? 'Selected from the uncertain ranker pool via Thompson draw θ ~ Beta(α, β) so cold or low-impression items gather signal.'
                          : 'Preserved in LightGBM LambdaRank order using 20 point-in-time user, item, and pair features.'}
                      </p>
                      <div className="divide-y divide-rule2 text-[13px] tabular">
                        <div className="py-1.5 flex justify-between">
                          <span className="text-ink2">Item ID</span>
                          <span className="font-mono font-medium text-ink">{selectedItem.item_id}</span>
                        </div>
                        <div className="py-1.5 flex justify-between">
                          <span className="text-ink2">Ranker score</span>
                          <span className="font-mono text-ink">{selectedItem.score.toFixed(4)}</span>
                        </div>
                        {selectedItem.theta !== null && (
                          <div className="py-1.5 flex justify-between">
                            <span className="text-ink2">Thompson draw θ</span>
                            <span className="font-mono text-saffron-dark font-semibold">
                              {selectedItem.theta < 0.0001
                                ? `${(selectedItem.theta * 100).toExponential(1)}%`
                                : `${(selectedItem.theta * 100).toFixed(3)}%`}
                            </span>
                          </div>
                        )}
                        {slotStats && (
                          <>
                            <div className="py-1.5 flex justify-between">
                              <span className="text-ink2">Posterior Beta(α, β)</span>
                              <span className="font-mono text-ink">
                                ({slotStats.alpha < 0.01 ? slotStats.alpha.toFixed(4) : slotStats.alpha.toFixed(2)},{' '}
                                {slotStats.beta.toFixed(2)})
                              </span>
                            </div>
                            <div className="py-1.5 flex justify-between">
                              <span className="text-ink2">Clicks / imps</span>
                              <span className="font-mono text-ink">
                                {slotStats.clicks} / {slotStats.impressions}
                              </span>
                            </div>
                            <div className="py-1.5 flex justify-between">
                              <span className="text-ink2">Posterior mean</span>
                              <span className="font-mono text-ink">
                                {(slotStats.mean * 100).toFixed(slotStats.mean < 0.001 ? 4 : 2)}%
                              </span>
                            </div>
                          </>
                        )}
                      </div>
                      <Button size="sm" variant="primary" onClick={() => simulateClick(selectedItem)} className="w-full">
                        <MousePointerClick className="w-3.5 h-3.5" />
                        Simulate click (POST /feedback)
                      </Button>
                    </div>
                  )}
                </Section>

                {/* Latency waterfall */}
                <Section title="Latency" meta="per-stage timings">
                  <div className="space-y-3 text-[13px] tabular">
                    {timingRows.map((r) => {
                      const val = timings[r.key] ?? 0;
                      const pct = Math.max(2, Math.min(100, (val / totalMs) * 100));
                      return (
                        <div key={r.key} className="grid grid-cols-[80px_1fr_72px] items-center gap-2.5">
                          <span className="text-ink2 whitespace-nowrap">{r.label}</span>
                          <div className="h-4 bg-panel rounded-[3px] overflow-hidden">
                            <div
                              className="h-full rounded-[3px] transition-all"
                              style={{ width: `${pct}%`, backgroundColor: r.color }}
                            />
                          </div>
                          <span className="text-right font-mono text-ink whitespace-nowrap">{val.toFixed(2)} ms</span>
                        </div>
                      );
                    })}
                    <div className="pt-2.5 border-t border-ink flex justify-between font-semibold text-ink">
                      <span>Total</span>
                      <span className="font-mono">{(timings.total_ms || 0).toFixed(2)} ms</span>
                    </div>
                    <p className="text-[12px] text-ink3 leading-snug">
                      Cache stores only the ranked list; bandit sampling executes after cache so exploration never
                      freezes.
                    </p>
                  </div>
                </Section>

                {/* Request JSON box */}
                <Section title="Request" meta="200 OK">
                  <pre className="bg-[#0E1A26] text-[#DCE6F0] rounded-[10px] p-4 font-mono text-[12px] leading-relaxed overflow-x-auto">
{`POST /recommend
{
  "user_id": ${slate.user_id},
  "k": ${k},
  "explore": ${explore},
  "use_cache": ${useCache}
}

→ source: ${slate.source}
→ cache_hit: ${slate.cache_hit}
→ explore: ${slate.items.filter((i) => i.source === 'explore').length} slots
→ total_ms: ${fmtNum(timings.total_ms, 2)}
→ version: ${slate.model_version}`}
                  </pre>
                </Section>
              </div>

              {/* Live Side-by-side Policy Comparison */}
              <Section title="Side-by-side policy diff" meta="Same visitor, live inference (no impression side effect)">
                {!compare ? (
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-panel rounded-[10px] p-4 border border-rule2">
                    <p className="text-[13.5px] text-ink2">
                      Compare Popularity, Two-Tower retrieval, LightGBM LambdaRank, and + Thompson Bandit on visitor{' '}
                      <span className="font-mono font-semibold text-ink">{slate.user_id}</span>.
                    </p>
                    <Button size="sm" variant="primary" onClick={runCompare} disabled={comparing}>
                      {comparing ? 'Comparing…' : 'Compare all 4 policies'}
                    </Button>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="flex justify-end">
                      <Button size="sm" onClick={runCompare} disabled={comparing}>
                        Re-run comparison
                      </Button>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                      {[
                        { key: 'popularity', title: 'Popularity', desc: 'Recency baseline' },
                        { key: 'two_tower', title: 'Two-Tower', desc: 'Stage 1 ANN only' },
                        { key: 'lightgbm', title: '+ LightGBM', desc: 'Stage 2 exploit' },
                        { key: 'bandit', title: '+ Thompson Bandit', desc: 'Full serving slate' },
                      ].map((col) => {
                        const pol = compare.policies[col.key];
                        if (!pol) return null;
                        return (
                          <div key={col.key} className="border border-rule rounded-[10px] bg-white overflow-hidden">
                            <div className="px-3.5 py-2.5 bg-panel border-b border-rule flex items-center justify-between">
                              <div>
                                <div className="text-[13.5px] font-bold text-ink">{col.title}</div>
                                <div className="text-[11.5px] text-ink3">{col.desc}</div>
                              </div>
                              <span className="font-mono text-[11.5px] text-ink2 tabular">
                                {pol.latency_ms.toFixed(1)}ms
                              </span>
                            </div>
                            <div className="divide-y divide-rule2 text-[12px]">
                              {pol.items.slice(0, 10).map((it) => (
                                <div key={`${col.key}-${it.position}`} className="px-3.5 py-1.5 flex items-center justify-between gap-2">
                                  <div className="flex items-center gap-2 min-w-0">
                                    <span className="text-ink3 tabular w-4">{it.position + 1}</span>
                                    <span className="font-mono text-ink truncate">{it.item_id}</span>
                                  </div>
                                  <div className="flex items-center gap-1 shrink-0">
                                    {it.source === 'explore' && <Tag tone="explore">explore</Tag>}
                                    {it.is_cold && <Tag tone="cold">cold</Tag>}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </Section>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
