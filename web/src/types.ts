export interface HealthResponse {
  status: string;
  model_version: string;
  n_items: number;
  index_backend: string;
  cache_backend: string;
  bandit_backend?: string;
  retriever: string;
  ranker: string;
  index_ok?: boolean;
}

export interface SlateItem {
  item_id: number;
  position: number;
  source: 'exploit' | 'explore' | string;
  score: number;
  category_id: number;
  is_cold: boolean;
  theta: number | null;
}

export interface RecommendResponse {
  user_id: number;
  items: SlateItem[];
  cache_hit: boolean;
  source: string;
  timings_ms: Record<string, number>;
  model_version: string;
}

export interface FeedbackResponse {
  item_id: number;
  impressions: number;
  clicks: number;
}

export interface BanditStats {
  item_id: number;
  alpha: number;
  beta: number;
  impressions: number;
  clicks: number;
  mean: number;
}

export interface MetricsSnapshot {
  counters: Record<string, number>;
  cache_hit_ratio: number;
  explore_slots_per_req: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  latency_p99_ms: number;
  latency_mean_ms: number;
  latency_count: number;
  latency_sum_ms: number;
  histogram: { le: string; count: number }[];
  health?: HealthResponse;
}

export interface DataReport {
  events: number;
  users: number;
  items: number;
  days: number;
  event_mix: { view: number; addtocart: number; transaction: number };
  items_with_category: number;
  items_with_price: number;
  window_events: { tower: number; ranker: number; test: number };
  window_users: { tower: number; ranker: number; test: number };
  sparsity: number;
}

export interface AblationMetrics {
  n_users: number;
  'recall@10': number;
  'recall@50': number | null;
  'recall@100': number | null;
  'ndcg@10': number;
  'mrr@10': number;
  'hit_rate@10'?: number;
  'coverage@10': number;
  'diversity@10': number;
  'novelty@10'?: number;
  'cold_item_share@10': number;
  'cold_item_recall@10': number | null;
  'ndcg@10[cold_users]': number | null;
  'n[cold_users]': number;
  'ndcg@10[warm_users]': number | null;
  'n[warm_users]': number;
  sim_ctr: number;
}

export interface TestResult {
  diff: number;
  se: number;
  t: number;
  dof: number;
  p: number;
  ci_low: number;
  ci_high: number;
  rel_lift: number;
  rel_ci_low: number;
  rel_ci_high: number;
  significant: boolean;
}

export interface ExperimentReport {
  n_control: number;
  n_treatment: number;
  mean_control: number;
  mean_treatment: number;
  theta: number;
  corr_y_x: number;
  variance_reduction: number;
  naive: TestResult;
  cuped: TestResult;
  power: {
    alpha: number;
    power: number;
    mde_naive: number;
    mde_cuped: number;
    n_per_arm_for_observed_effect_naive: number;
    n_per_arm_for_observed_effect_cuped: number;
  };
  srm_p: number;
  aa_test: {
    iterations: number;
    alpha: number;
    false_positive_rate_naive: number;
    false_positive_rate_cuped: number;
  };
  baseline: string;
  covariate: string;
  sessions: number;
  k: number;
  pooled_ctr_control: number;
  pooled_ctr_treatment: number;
}

export interface OpeTarget {
  true_value: number;
  IPS: number;
  SNIPS: number;
  DR: number;
  IPS_ci95: [number, number];
  DR_ci95: [number, number];
  abs_error: { IPS: number; SNIPS: number; DR: number };
}

export interface OpeReport {
  _meta: {
    users: number;
    action_set: number;
    logging_policy: string;
    naive_logged_mean_reward: number;
  };
  [target: string]: OpeTarget | OpeReport['_meta'];
}

export interface TrainingEpoch {
  epoch: number;
  loss: number;
  'val_recall@100': number;
}

export interface RankerTrainingReport {
  dataset: {
    users: number;
    rows: number;
    positive_rate: number;
    candidate_recall: number;
  };
  'val_ndcg@10_retrieval_order': number;
  'val_ndcg@10_ranker': number;
  val_groups_with_positive: number;
  note: string;
  feature_importance: Record<string, number>;
  meta: {
    version: string;
    retrieval_type: string;
    ranker_type: string;
    T1: number;
    T2: number;
    dataset: string;
  };
}

export interface BenchPhase {
  n: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  mean_ms: number;
  qps: number;
  breakdown_mean_ms?: Record<string, number>;
}

export interface BenchmarkReport {
  mode: 'inprocess' | 'http';
  concurrency?: number;
  index_backend?: string;
  cache_backend?: string;
  bandit_backend?: string;
  retriever?: string;
  ranker?: string;
  requests: number;
  uncached: BenchPhase;
  cached: BenchPhase;
  hardware: {
    platform: string;
    python: string;
    cpu_count: number;
    processor: string;
  };
}

export interface DriftFeature {
  psi: number;
  severity: 'stable' | 'moderate' | 'major';
  ks_stat: number;
  ks_p_value: number;
  ref_mean: number;
  cur_mean: number;
}

export interface DriftReport {
  windows: Record<
    string,
    {
      n_events: number;
      n_users: number;
      n_items: number;
      category_entropy_bits: number;
      event_mix: { view: number; addtocart: number; transaction: number };
    }
  >;
  new_item_rate_in_test_vs_tower: number;
  new_user_rate_in_test_vs_pre_T2: number;
  comparisons: Record<string, Record<string, DriftFeature>>;
  embedding_health: {
    available: boolean;
    n_vectors?: number;
    dim?: number;
    norm_mean?: number;
    norm_std?: number;
    cold_item_count?: number;
    cold_item_share?: number;
    cold_norm_mean?: number | null;
    warm_norm_mean?: number | null;
    random_pair_cosine_mean?: number;
    random_pair_cosine_std?: number;
    collapse_warning?: boolean;
  };
}

export interface OnnxExportReport {
  user_tower_onnx_bytes: number;
  item_tower_onnx_bytes: number;
  user_tower_max_abs_diff: number;
  item_tower_max_abs_diff: number;
  parity_ok: boolean;
  n_iters: number;
  pytorch_user_tower_cpu: { p50_ms: number; p95_ms: number; p99_ms: number; mean_ms: number };
  onnxruntime_user_tower_cpu: { p50_ms: number; p95_ms: number; p99_ms: number; mean_ms: number };
  speedup_p50: number;
  speedup_p95: number;
}

export interface OverviewPayload {
  health: HealthResponse;
  metrics: MetricsSnapshot;
  data_report?: DataReport;
  ablation?: Record<string, AblationMetrics>;
  experiment_popularity?: ExperimentReport;
  experiment_single_stage?: ExperimentReport;
  benchmark_inprocess?: BenchmarkReport;
  benchmark_http?: BenchmarkReport;
  drift?: DriftReport;
  onnx_export?: OnnxExportReport;
  two_tower_training?: TrainingEpoch[];
  ranker_training?: RankerTrainingReport;
}

export interface InterfexValidationCell {
  scenario: string;
  design: string;
  estimator: string;
  truth: number;
  mean_estimate: number;
  bias: number;
  rmse: number;
  sd_estimate: number;
  mean_se: number;
  coverage: number;
  reject_h0: number;
}

export interface InterfexValidationReport {
  interfex_version: string;
  seed: number;
  validation: {
    replicates: number;
    seed: number;
    cells: InterfexValidationCell[];
    worlds: Record<string, Record<string, number>>;
  };
  cluster_sweep: {
    gamma: number;
    replicates: number;
    n_network: number;
    rows: {
      p_out: number;
      edge_cut: number;
      clusters: number;
      purity: number;
      truth: number;
      viable: boolean;
      unit_bias: number;
      unit_rmse: number;
      cluster_bias?: number;
      cluster_rmse?: number;
      cluster_coverage?: number;
      theory_bias_neg_gamma_cut: number;
    }[];
  };
  peeking: {
    n_per_arm_planned: number;
    looks: number;
    alpha: number;
    delta_plan: number;
    bounds: { pocock: number[]; obf: number[] };
    effects: Record<
      string,
      Record<
        string,
        { reject_rate: number; mean_sample_fraction: number } | number
      >
    >;
  };
}

export interface InterfexEstimate {
  method: string;
  est: number;
  se: number;
  lo: number;
  hi: number;
  p: number;
  n: number;
  extra?: Record<string, unknown>;
}

export interface InterfexAnalysis {
  n: number;
  arms: { control: number; treatment: number; counted_in: string };
  srm_p: number;
  covariate_smd?: number;
  icc?: number;
  mean_cluster_size?: number;
  design_effect?: number;
  estimates: InterfexEstimate[];
  primary: InterfexEstimate;
  mde: number;
  warnings: string[];
  verdict: string;
}

export interface InterfexMonitorPoint {
  look: number;
  n: number;
  estimate: number;
  ci_low: number;
  ci_high: number;
  always_valid_p: number;
  can_stop: boolean;
}

export interface InterfexRetailRocketReport {
  interfex_version: string;
  dataset: string;
  n_users_total: number;
  sessions: number;
  k: number;
  alpha: number;
  looks: number;
  experiments: Record<
    string,
    {
      baseline: string;
      n_users: number;
      analysis: InterfexAnalysis;
      monitor: InterfexMonitorPoint[];
      subgroups: Record<
        string,
        { n: number; est: number; se: number; lo: number; hi: number; p: number }
      >;
      mean_ctrl: number;
      mean_treat: number;
    }
  >;
  cluster_audit: {
    available: boolean;
    reason?: string;
    note?: string;
    n_users?: number;
    n_clusters?: number;
    mean_cluster_size?: number;
    icc_outcome_ctr?: number;
    icc_pre_ctr?: number;
    deff_outcome_ctr?: number;
    deff_pre_ctr?: number;
    effective_n_outcome?: number;
    n_per_arm_10pct_rel_lift_unit?: number;
    n_per_arm_10pct_rel_lift_cluster?: number;
    aa_cluster_analysis?: InterfexAnalysis;
  } | null;
  multiple_testing: {
    m: number;
    alpha: number;
    tests: {
      name: string;
      baseline: string;
      segment: string;
      n: number;
      est: number;
      p_raw: number;
      p_bonferroni: number;
      p_holm: number;
      p_bh: number;
      sig_raw: boolean;
      sig_bh: boolean;
    }[];
  };
}

export interface AllReportsPayload {
  data_report?: DataReport;
  ablation?: Record<string, AblationMetrics>;
  experiment_popularity?: ExperimentReport;
  experiment_single_stage?: ExperimentReport;
  ope?: OpeReport;
  interfex_validation?: InterfexValidationReport;
  interfex_retailrocket?: InterfexRetailRocketReport;
  two_tower_training?: TrainingEpoch[];
  ranker_training?: RankerTrainingReport;
  benchmark_inprocess?: BenchmarkReport;
  benchmark_http?: BenchmarkReport;
  drift?: DriftReport;
  onnx_export?: OnnxExportReport;
}

export interface UserContext {
  user_id: number;
  has_history: boolean;
  n_events: number;
  n_buy?: number;
  recency_days?: number | null;
  mean_price_tier?: number | null;
  n_seen: number;
  history: { item_id: number; category_id: number; price_tier: number; is_cold: boolean }[];
}

export interface CompareResponse {
  user_id: number;
  has_history: boolean;
  k: number;
  seen_excluded?: number;
  policies: Record<string, { latency_ms: number; items: SlateItem[] }>;
}

export interface BanditOverview {
  backend: string;
  prior: {
    alpha0: number;
    beta0: number;
    kappa: number;
    cat_shrinkage: number;
    min_impressions: number;
    n_explore: number;
    explore_positions: number[];
  };
  global: { impressions: number; clicks: number; posterior_mean: number };
  top_items: {
    item_id: number;
    category_id: number;
    is_cold: boolean;
    impressions: number;
    clicks: number;
    alpha: number;
    beta: number;
    posterior_mean: number;
  }[];
  top_categories: { category_id: number; impressions: number; clicks: number; shrunk_ctr: number }[];
  tracked_items: number;
  tracked_categories: number;
}

export interface ColdItemsResponse {
  cold_threshold: number;
  total_cold_items: number;
  items: {
    item_id: number;
    category_id: number;
    pre_cutoff_events: number;
    price_tier: number;
    impressions: number;
    clicks: number;
    alpha: number;
    beta: number;
    posterior_mean: number;
  }[];
}
