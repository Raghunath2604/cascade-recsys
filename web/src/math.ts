/** Pure client-side statistical helpers matching evaluation/ab_cuped.py (no mock approximations). */

// Lanczos log-gamma approximation (accurate to ~1e-12 for positive reals)
export function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  let x = p[0];
  const zm = z - 1;
  for (let i = 1; i < g + 2; i++) x += p[i] / (zm + i);
  const t = zm + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
}

export function betaPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1 || a <= 0 || b <= 0) return 0;
  const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logB);
}

export function betaCurve(a: number, b: number, xMax = 0.25, points = 90): { x: number; y: number }[] {
  const out: { x: number; y: number }[] = [];
  for (let i = 1; i < points; i++) {
    const x = (i / points) * xMax;
    out.push({ x: Number((x * 100).toFixed(2)), y: Number(betaPdf(x, a, b).toFixed(4)) });
  }
  return out;
}

// Peter J. Acklam inverse standard normal CDF approximation (~1.15e-9 error)
export function normPpf(p: number): number {
  if (p <= 0 || p >= 1) return Number.NaN;
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const plow = 0.02425;
  const phigh = 1 - plow;
  if (p < plow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > phigh) {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

export function requiredNPerArm(baseCtr: number, relLiftPct: number, rho: number, alpha = 0.05, power = 0.8) {
  const delta = baseCtr * (relLiftPct / 100);
  if (delta <= 0) return { naive: Infinity, cuped: Infinity, varReduction: rho * rho };
  const sd = Math.sqrt(baseCtr * (1 - baseCtr));
  const z = normPpf(1 - alpha / 2) + normPpf(power);
  const naive = 2 * Math.pow((z * sd) / delta, 2);
  const varReduction = Math.min(0.99, Math.max(0, rho * rho));
  const cuped = naive * (1 - varReduction);
  return { naive: Math.ceil(naive), cuped: Math.ceil(cuped), varReduction };
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtNum(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toFixed(digits);
}

export function fmtPval(p: number): string {
  if (p < 0.001) return p.toExponential(2);
  return p.toFixed(3);
}

// Standard normal draw (Box-Muller)
function randNormal(): number {
  const u1 = Math.max(1e-12, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Marsaglia & Tsang (2000) Gamma(shape, 1) sampler for exact Beta draws in browser Snapshot mode
export function sampleGamma(shape: number): number {
  if (shape <= 0) return 0;
  if (shape < 1) {
    return sampleGamma(shape + 1) * Math.pow(Math.max(1e-12, Math.random()), 1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number;
    let v: number;
    do {
      x = randNormal();
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = Math.random();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(Math.max(1e-12, u)) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

export function sampleBeta(alpha: number, beta: number): number {
  const x = sampleGamma(Math.max(alpha, 1e-4));
  const y = sampleGamma(Math.max(beta, 1e-4));
  const s = x + y;
  return s > 0 ? x / s : alpha / (alpha + beta);
}
