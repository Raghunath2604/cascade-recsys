import { useCallback, useEffect, useState } from 'react';
import { api, getApiMode } from './api';
import { BrandMark, ErrorBanner, LoadingBlock, StatusDot } from './components/ui';
import { Evaluation } from './pages/Evaluation';
import { Experiments } from './pages/Experiments';
import { Exploration } from './pages/Exploration';
import { Interfex } from './pages/Interfex';
import { Models } from './pages/Models';
import { Operations } from './pages/Operations';
import { Overview, type NavTab } from './pages/Overview';
import { Playground } from './pages/Playground';
import type { AllReportsPayload, OverviewPayload } from './types';

const NAV: { id: NavTab; label: string }[] = [
  { id: 'overview', label: 'Overview' },
  { id: 'playground', label: 'Playground' },
  { id: 'exploration', label: 'Exploration' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'interfex', label: 'Interfex' },
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'models', label: 'Models' },
  { id: 'operations', label: 'Operations' },
];

export default function App() {
  const [tab, setTab] = useState<NavTab>('overview');
  const [overview, setOverview] = useState<OverviewPayload | null>(null);
  const [reports, setReports] = useState<AllReportsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3400);
  }, []);

  const loadData = useCallback(async () => {
    setError(null);
    try {
      const [ov, rep] = await Promise.all([api.overview(), api.reports()]);
      setOverview(ov);
      setReports(rep);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const healthy = overview?.health?.status === 'ok';
  const mode = getApiMode();
  const modeLabel =
    mode === 'live'
      ? 'Live API'
      : mode === 'snapshot'
        ? 'Snapshot · RetailRocket'
        : error
          ? 'Disconnected'
          : 'Connecting';

  return (
    <div className="min-h-screen bg-paper text-ink flex flex-col">
      {/* Top editorial navigation bar */}
      <header className="sticky top-0 z-30 h-[66px] bg-paper/95 backdrop-blur border-b border-rule px-4 lg:px-8 flex items-center gap-3 lg:gap-4">
        <button
          onClick={() => setTab('overview')}
          className="flex items-center gap-2 shrink-0 mr-1 lg:mr-3 focus:outline-none"
        >
          <BrandMark />
          <span className="font-serif italic font-bold text-[22px] tracking-[-0.02em] text-ink">
            cascade
          </span>
        </button>

        <nav className="flex items-center h-full overflow-x-auto no-scrollbar gap-0.5">
          {NAV.map((item) => {
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`relative h-full px-2 lg:px-2.5 text-[14px] whitespace-nowrap transition-colors ${
                  active ? 'text-ink font-semibold' : 'text-ink2 font-medium hover:text-ink'
                }`}
              >
                {item.label}
                {active && (
                  <span className="absolute left-2 right-2 bottom-0 h-[3px] bg-petrol rounded-t-full" />
                )}
              </button>
            );
          })}
        </nav>

        <div className="ml-auto hidden sm:flex items-center gap-2.5 shrink-0">
          <span className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full bg-panel text-[12px] font-semibold text-ink2 whitespace-nowrap">
            <StatusDot tone={healthy ? (mode === 'snapshot' ? 'warn' : 'ok') : error ? 'bad' : 'warn'} />
            {modeLabel}
          </span>
          {overview?.health?.model_version && (
            <span className="text-[12px] font-mono text-ink3 hidden 2xl:inline">
              v{overview.health.model_version}
            </span>
          )}
          <div
            className="w-8 h-8 rounded-full bg-petrol text-white flex items-center justify-center font-semibold text-[12.5px]"
            title="Cascade RecSys Engineering Console"
          >
            RG
          </div>
        </div>
      </header>

      {/* Main page container */}
      <main className="flex-1 w-full max-w-[1440px] mx-auto px-5 lg:px-12 py-8 lg:py-10">
        {error && (
          <div className="mb-6">
            <ErrorBanner error={error} onRetry={loadData} />
          </div>
        )}

        {!overview && !error && <LoadingBlock label="Connecting to FastAPI backend…" />}

        {overview && reports && (
          <>
            {tab === 'overview' && <Overview data={overview} onNavigate={setTab} onRefresh={loadData} />}
            {tab === 'playground' && <Playground onToast={showToast} />}
            {tab === 'exploration' && <Exploration onToast={showToast} />}
            {tab === 'experiments' && <Experiments reports={reports} />}
            {tab === 'interfex' && <Interfex reports={reports} />}
            {tab === 'evaluation' && <Evaluation reports={reports} />}
            {tab === 'models' && <Models reports={reports} />}
            {tab === 'operations' && <Operations reports={reports} />}
          </>
        )}
      </main>

      <footer className="border-t border-rule2 px-5 lg:px-12 py-4 text-[12.5px] text-ink3 flex flex-wrap items-center justify-between gap-2">
        <span>
          Cascade RecSys · PyTorch Two-Tower → Qdrant HNSW → LightGBM LambdaRank → Redis Thompson Bandit
        </span>
        <span className="font-mono">
          {overview?.health
            ? `${overview.health.index_backend} · ${overview.health.cache_backend} · ${overview.health.n_items.toLocaleString()} items`
            : 'FastAPI + React/TypeScript'}
        </span>
      </footer>

      {toast && (
        <div
          role="status"
          className="fixed bottom-5 right-5 z-50 bg-[#0E1A26] text-white text-[13.5px] px-4 py-2.5 rounded-[9px] shadow-lg border border-white/10 max-w-md"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
