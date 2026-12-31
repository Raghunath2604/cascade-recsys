import { useCallback, useEffect, useState } from 'react';
import { api, getApiMode } from './api';
import { ErrorBoundary } from './components/ErrorBoundary';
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

const NAV: { id: NavTab; label: string; path: string }[] = [
  { id: 'overview', label: 'Overview', path: '/' },
  { id: 'playground', label: 'Playground', path: '/playground' },
  { id: 'exploration', label: 'Exploration', path: '/exploration' },
  { id: 'experiments', label: 'Experiments', path: '/experiments' },
  { id: 'interfex', label: 'Interfex', path: '/interfex' },
  { id: 'evaluation', label: 'Evaluation', path: '/evaluation' },
  { id: 'models', label: 'Models', path: '/models' },
  { id: 'operations', label: 'Operations', path: '/operations' },
];

const PATH_TO_TAB = new Map<string, NavTab>(NAV.map((n) => [n.path, n.id]));
const TAB_TO_PATH = new Map<NavTab, string>(NAV.map((n) => [n.id, n.path]));
const TAB_TO_LABEL = new Map<NavTab, string>(NAV.map((n) => [n.id, n.label]));

function readTabFromLocation(): NavTab {
  const raw = window.location.pathname.replace(/\/+$/, '') || '/';
  return PATH_TO_TAB.get(raw) ?? 'overview';
}

export default function App() {
  const [tab, setTab] = useState<NavTab>(readTabFromLocation);
  const [overview, setOverview] = useState<OverviewPayload | null>(null);
  const [reports, setReports] = useState<AllReportsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const navigate = useCallback((next: NavTab) => {
    setTab(next);
    const targetPath = TAB_TO_PATH.get(next) || '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState(null, '', targetPath);
    }
    window.scrollTo({ top: 0 });
  }, []);

  useEffect(() => {
    const raw = window.location.pathname.replace(/\/+$/, '') || '/';
    if (!PATH_TO_TAB.has(raw)) {
      window.history.replaceState(null, '', '/');
    }
    const onPop = () => {
      setTab(readTabFromLocation());
      window.scrollTo({ top: 0 });
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  useEffect(() => {
    const label = TAB_TO_LABEL.get(tab) ?? 'Overview';
    document.title =
      tab === 'overview'
        ? 'Cascade RecSys × Interfex — Two-Stage Behavioural Recommendation Engine'
        : `${label} · Cascade RecSys × Interfex`;
  }, [tab]);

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
          onClick={() => navigate('overview')}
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
              <a
                key={item.id}
                href={item.path}
                onClick={(e) => {
                  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
                  e.preventDefault();
                  navigate(item.id);
                }}
                className={`relative h-full px-2 lg:px-2.5 text-[14px] whitespace-nowrap transition-colors inline-flex items-center ${
                  active ? 'text-ink font-semibold' : 'text-ink2 font-medium hover:text-ink'
                }`}
              >
                {item.label}
                {active && (
                  <span className="absolute left-2 right-2 bottom-0 h-[3px] bg-petrol rounded-t-full" />
                )}
              </a>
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
            title="Cascade RecSys × Interfex Engineering Console"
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
          <ErrorBoundary resetKey={tab}>
            {tab === 'overview' && <Overview data={overview} onNavigate={navigate} onRefresh={loadData} />}
            {tab === 'playground' && <Playground onToast={showToast} />}
            {tab === 'exploration' && <Exploration onToast={showToast} />}
            {tab === 'experiments' && <Experiments reports={reports} />}
            {tab === 'interfex' && <Interfex reports={reports} />}
            {tab === 'evaluation' && <Evaluation reports={reports} />}
            {tab === 'models' && <Models reports={reports} />}
            {tab === 'operations' && <Operations reports={reports} />}
          </ErrorBoundary>
        )}
      </main>

      <footer className="border-t border-rule2 px-5 lg:px-12 py-4 text-[12.5px] text-ink3 flex flex-wrap items-center justify-between gap-2">
        <span>
          Cascade RecSys × Interfex · PyTorch Two-Tower → Qdrant HNSW → LightGBM LambdaRank → Redis Thompson Bandit + CUPED/mSPRT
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
