// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot of game records from /input/<id>.in and writes a ranked
// shortlist of at most 10 game ids to /output/<id>.out: the games under
// 25,000 total visits judged likeliest to pass 100,000 visits within the 30
// days after the snapshot.
//
// Method, fitted and validated on the 12 public practice snapshots
// (leave-one-snapshot-out with the official checker formula):
//
//   * A game breaks out only if its recent daily visits keep growing for
//     weeks: it needs ~2,500+ extra visits a day, every day, for 30 days.
//     A flat projection of the recent rate reaches 100k for almost no real
//     breakout, and an undamped growth extrapolation overshoots, so the
//     features include damped-growth projections (recent log-slope decaying
//     with 5/10/20-day half-lives) next to levels, slopes, growth shape,
//     favorites share, session length and age.
//   * Two models score every eligible game: a logistic regression for the
//     breakout probability and a ridge regression on log(final visits),
//     which learns from every game's outcome, not only the rare breakouts.
//     Their within-snapshot percentile ranks are summed; the top 10 of that
//     blend are the answer.
//   * A week where nothing breaks out is visible at platform level: the
//     established games' recent growth sags. When the median recent
//     log-slope of games at 25,000+ visits falls under the fitted
//     threshold, the answer is the empty list, the only answer that scores
//     on such a week.
//
// The program is deterministic: fixed fitted constants, no randomness, no
// clock, and total-order tie-breaks, so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  games: Game[];
}

// Fitted constants from the 12 practice snapshots (all eligible games,
// 2,325 games of which 68 broke out). MU/SD standardise the 24 features;
// W_LR/B_LR are the logistic regression, W_RIDGE/B_RIDGE the ridge
// regression on log(final visits).
const MU: number[] = [4.712229, 0.123865, 0.123144, 1.082297, 0.524672, 1.389871, 8.060291, -3.362625, 0.267957, 3.651685, 0.740038, 0.540603, -1.617513, -1.303449, 0.063433, -0.002141, 0.857266, 0.5, 0.5, 0.5, -1.94682, 0.065198, 0.168598, 0.092887];
const SD: number[] = [1.546112, 0.229282, 0.192442, 1.930075, 0.29847, 0.774814, 1.31499, 1.618795, 0.442895, 1.480906, 0.791649, 0.516917, 2.065463, 2.459233, 0.172989, 0.056619, 0.257262, 0.290169, 0.290169, 0.290169, 1.666113, 0.14421, 0.36779, 0.215265];
const W_LR: number[] = [0.243839, -0.242168, -0.407118, 0.064732, 0.365486, 0.292781, 0.0001, 0.220179, -0.386314, -0.650858, 0.489284, -0.786862, -0.110988, 0.083893, 0.178006, 0.835335, 0.078376, 0.481638, 0.527713, -0.559384, -0.03017, 0.103896, 0.063651, 0.579262];
const B_LR = -2.293874;
const W_RIDGE: number[] = [0.125112, -0.925343, -0.262066, -0.000067, 0.02956, 0.037816, 0.48204, 0.190725, -0.08976, -0.061337, 0.531279, -0.24994, 0.032495, 0.269151, 0.098358, 0.361041, 0.252196, 0.005923, 0.03407, -0.040784, 0.363054, 0.064429, 0.082343, 0.530035];
const B_RIDGE = 9.04955;

// Median recent log-slope of established games under which a week is
// judged a no-breakout week (fitted on the practice weeks: breakout weeks
// sat at -0.0134 or higher, no-breakout weeks at -0.0248 or lower).
const EMPTY_WEEK_SLOPE = -0.019;

const ELIGIBLE_UNDER = 25000;
const TARGET = 100000;
const MAX_PICKS = 10;

function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(x, hi));
}

// Least-squares slope of a series against its own index.
function slopeOf(values: number[]): number {
  const m = values.length;
  if (m < 2) return 0;
  const xm = (m - 1) / 2;
  let ym = 0;
  for (const v of values) ym += v;
  ym /= m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - xm) * (values[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den === 0 ? 0 : num / den;
}

// Projected total visits after 30 more days when the recent daily level
// keeps growing at rate rho whose size halves every H days.
function projectedTotal(visits: number, recentLevel: number, rho: number, halfLife: number): number {
  let level = recentLevel;
  let rate = rho;
  let gained = 0;
  for (let day = 1; day <= 30; day++) {
    level *= Math.exp(rate);
    if (level > 200000) level = 200000;
    gained += level;
    rate = rho * Math.pow(0.5, day / halfLife);
  }
  return visits + gained;
}

interface Features {
  last3: number;
  slope: number;
  slope1: number;
  slope2: number;
  pace3: number;
  vector: number[]; // the 21 snapshot-local features; percentile slots filled later
}

function baseFeatures(game: Game): Features {
  const daily = game.daily_visits;
  const n = daily.length;
  const last = daily[n - 1];
  // Mean of the last three days (fewer when the record is shorter, as in
  // the brief's 7-day example; hidden snapshots always carry 14).
  const tail = Math.min(3, n);
  let tailSum = 0;
  for (let i = n - tail; i < n; i++) tailSum += daily[i];
  const last3 = tailSum / tail;
  let sumFirst = 0;
  let sumLast = 0;
  for (let i = 0; i < Math.min(7, n); i++) sumFirst += daily[i];
  for (let i = n - Math.min(7, n); i < n; i++) sumLast += daily[i];
  const first7 = sumFirst / Math.min(7, n);
  const last7 = sumLast / Math.min(7, n);
  const logs = daily.map((v) => Math.log(v + 1));
  const slope = slopeOf(logs);
  const slope1 = slopeOf(logs.slice(0, 7));
  const slope2 = n >= 11 ? slopeOf(logs.slice(7)) : slope;
  let total = 0;
  let peak = 0;
  for (const v of daily) {
    total += v;
    if (v > peak) peak = v;
  }
  const mean = total / n;
  let varSum = 0;
  for (const v of daily) varSum += (v - mean) * (v - mean);
  const cv = mean > 0 ? Math.sqrt(varSum / n) / mean : 0;
  const need = TARGET - game.visits;
  const pace3 = last3 / (need / 30);
  const rho = clamp(slope2, -0.05, 0.35);
  let steadyDays = 0;
  for (let i = n - Math.min(7, n); i < n; i++) if (daily[i] >= 0.5 * last3) steadyDays++;
  const consistency = steadyDays / Math.min(7, n);
  const favRatio = game.visits > 0 ? game.favorites / game.visits : 0;
  const s2 = clamp(slope2, -0.05, 0.6);
  const vector = [
    Math.log1p(last3),
    s2,
    clamp(slope, -0.05, 0.6),
    Math.log(Math.max(last7 / Math.max(first7, 1), 0.05)),
    favRatio * 10,
    game.avg_session_min / 10,
    Math.log1p(game.visits),
    Math.log(Math.max(pace3, 0.001)),
    game.days_since_release <= 14 ? 1 : 0,
    Math.log1p(game.days_since_release),
    cv,
    Math.log(Math.max(peak / Math.max(last3, 1), 0.2)),
    Math.log(projectedTotal(game.visits, last3, rho, 10) / need),
    Math.log(projectedTotal(game.visits, last3, rho, 20) / need),
    clamp(slope1, -0.05, 0.6),
    clamp(Math.min(slope1, slope2), -0.05, 0.6),
    consistency,
    0, // percentile of last3 among eligible games, set by rankSnapshot
    0, // percentile of pace3
    0, // percentile of slope2
    Math.log(projectedTotal(game.visits, last3, rho, 5) / need),
    s2 * favRatio * 10,
    (s2 * game.avg_session_min) / 10,
    (game.days_since_release <= 7 ? 1 : 0) * s2,
  ];
  return { last3, slope, slope1, slope2, pace3, vector };
}

function medianOf(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

// Percentile of each element: share of the other values strictly below it.
function percentiles(values: number[]): number[] {
  const sorted = [...values].sort((a, b) => a - b);
  const denom = Math.max(1, values.length - 1);
  return values.map((v) => {
    let lo = 0;
    let hi = sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] < v) lo = mid + 1;
      else hi = mid;
    }
    return lo / denom;
  });
}

function modelScore(weights: number[], bias: number, vector: number[], logistic: boolean): number {
  let s = bias;
  for (let j = 0; j < weights.length; j++) {
    s += weights[j] * ((vector[j] - MU[j]) / SD[j]);
  }
  return logistic ? 1 / (1 + Math.exp(-s)) : s;
}

function rankSnapshot(snapshot: Snapshot): string[] {
  const games = snapshot.games;
  // Week-kind signal: how the established games are trending.
  const establishedSlopes: number[] = [];
  for (const game of games) {
    if (game.visits >= ELIGIBLE_UNDER) {
      const logs = game.daily_visits.map((v) => Math.log(v + 1));
      establishedSlopes.push(game.daily_visits.length >= 11 ? slopeOf(logs.slice(7)) : slopeOf(logs));
    }
  }
  if (establishedSlopes.length > 0 && medianOf(establishedSlopes) < EMPTY_WEEK_SLOPE) {
    return [];
  }
  const eligible = games.filter((g) => g.visits < ELIGIBLE_UNDER);
  if (eligible.length === 0) return [];
  const feats = eligible.map(baseFeatures);
  // Fill the within-snapshot percentile slots (indexes 17, 18, 19) by
  // position in the stable ascending order of each raw feature.
  const slots: Array<[number, (f: Features) => number]> = [
    [17, (f) => f.last3],
    [18, (f) => f.pace3],
    [19, (f) => f.slope2],
  ];
  for (const [slot, pick] of slots) {
    const order = feats.map((f, i) => ({ key: pick(f), i }));
    order.sort((a, b) => a.key - b.key || a.i - b.i);
    const denom = Math.max(1, feats.length - 1);
    order.forEach((entry, position) => {
      feats[entry.i].vector[slot] = position / denom;
    });
  }
  const lrScores = feats.map((f) => modelScore(W_LR, B_LR, f.vector, true));
  const ridgeScores = feats.map((f) => modelScore(W_RIDGE, B_RIDGE, f.vector, false));
  const lrPct = percentiles(lrScores);
  const ridgePct = percentiles(ridgeScores);
  const ranked = eligible.map((game, i) => ({
    id: game.id,
    blend: lrPct[i] + ridgePct[i],
    prob: lrScores[i],
    last3: feats[i].last3,
  }));
  ranked.sort((a, b) => b.blend - a.blend || b.prob - a.prob || b.last3 - a.last3 || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return ranked.slice(0, MAX_PICKS).map((r) => r.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const files = readdirSync(inDir)
    .filter((name) => name.endsWith('.in'))
    .sort();
  mkdirSync(outDir, { recursive: true });
  for (const file of files) {
    const snapshot = JSON.parse(readFileSync(join(inDir, file), 'utf8')) as Snapshot;
    const ranked = rankSnapshot(snapshot);
    const outName = `${file.slice(0, -'.in'.length)}.out`;
    writeFileSync(join(outDir, outName), `${JSON.stringify({ ranked })}\n`);
  }
}

main();
