// Nonogram solver for the make.fun "Build the best nonogram solver, 2 December 2026" bounty.
// Standard library only, deterministic, no network, no wall clock.
//
// The planted grids are i.i.d. noise, so the loose 60-70 puzzles have many solutions
// and exact line solving barely moves. Method, per puzzle:
//  1. Exact DP line solving (worklist propagation) to a fixed point.
//  2. A quick bounded backtracking search (small puzzles solve in a handful of nodes).
//  3. Belief propagation (sum-product over each line's clue, forward-backward DP,
//     messages clamped to +/-30, damped 0.5, 100 iterations) -> MAP grid.
//  4. Coordinate descent on the MAP grid: re-solve each row/column to the placement
//     minimizing total min-flip cost (an exact coordinate step, since a re-solved
//     line changes each perpendicular line in at most one cell).
//  5. Decimation ladder: fix the cells whose BP belief is at least T in magnitude to
//     the MAP value and exact-solve the rest (propagation + probing + bounded search).
//     Start at T=30; a contradiction goes higher (fewer cells fixed, a confident cell
//     was wrong), a failed search goes lower (more cells fixed).
//  6. Fallback: the descent grid.
//
// Deterministic: fixed iteration/node budgets and a seeded PRNG (mulberry32) only;
// no Math.random, no wall clock, no network.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Deterministic search budget. Puzzles that propagation and probing can crack need
// far fewer nodes than this; the cap only stops hopeless searches from burning time.
// Per-stage node budget for the exact backtracking search (set before each call).
let NODE_BUDGET = 20000;
// A line with more placements than this is not used for probing or branching.
const PLACEMENT_CAP = 300;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * Solve one line in place. `line` holds UNKNOWN/EMPTY/FILLED per cell, `clue` its block
 * lengths. Returns -1 on contradiction, 0 if nothing changed, 1 if cells were fixed.
 * Uses prefix/suffix DP over the blocks, so it is exact and never enumerates placements.
 * (A block that touches the line's edge is only valid when it is the first/last block.)
 */
function solveLine(clue: number[], line: Int8Array): number {
  const n = line.length;
  const k = clue.length;
  // Prefix counts of cells that cannot be empty (FILLED) / cannot be filled (EMPTY).
  const noEmpty = new Int16Array(n + 1);
  const noFill = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    noEmpty[i + 1] = noEmpty[i] + (line[i] === FILLED ? 1 : 0);
    noFill[i + 1] = noFill[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const canEmpty = (a: number, b: number) => noEmpty[b]! - noEmpty[a]! === 0;
  const canFill = (a: number, b: number) => noFill[b]! - noFill[a]! === 0;

  const W = k + 1;
  // pref[i][j]: first j blocks fit inside cells [0..i).
  const pref = new Uint8Array((n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) pref[i * W] = pref[(i - 1) * W] === 1 && canEmpty(i - 1, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = canEmpty(i - 1, i) && pref[(i - 1) * W + j] === 1;
      if (!ok && i >= L && canFill(i - L, i)) {
        ok = i - L === 0 ? j === 1 : canEmpty(i - L - 1, i - L) && pref[(i - L - 1) * W + j - 1] === 1;
      }
      pref[i * W + j] = ok ? 1 : 0;
    }
  }
  // suff[i][j]: blocks j..k-1 fit inside cells [i..n).
  const suff = new Uint8Array((n + 1) * W);
  suff[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) suff[i * W + k] = canEmpty(i, i + 1) && suff[(i + 1) * W + k] === 1 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = clue[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = canEmpty(i, i + 1) && suff[(i + 1) * W + j] === 1;
      if (!ok && i + L <= n && canFill(i, i + L)) {
        ok = i + L === n ? j === k - 1 : canEmpty(i + L, i + L + 1) && suff[(i + L + 1) * W + j + 1] === 1;
      }
      suff[i * W + j] = ok ? 1 : 0;
    }
  }
  if (pref[n * W + k] !== 1) return -1;

  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (line[i] !== UNKNOWN) continue;
    let canBeEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[i * W + j] === 1 && suff[(i + 1) * W + j] === 1) {
        canBeEmpty = true;
        break;
      }
    }
    let canBeFilled = false;
    for (let j = 0; j < k && !canBeFilled; j++) {
      const L = clue[j]!;
      for (let s = Math.max(0, i - L + 1); s <= i && !canBeFilled; s++) {
        if (s + L > n || !canFill(s, s + L)) continue;
        const beforeOK = s === 0 ? j === 0 : canEmpty(s - 1, s) && pref[(s - 1) * W + j] === 1;
        if (!beforeOK) continue;
        canBeFilled = s + L === n ? j === k - 1 : canEmpty(s + L, s + L + 1) && suff[(s + L + 1) * W + j + 1] === 1;
      }
    }
    if (!canBeEmpty && !canBeFilled) return -1;
    if (canBeFilled && !canBeEmpty) {
      line[i] = FILLED;
      changed = 1;
    } else if (canBeEmpty && !canBeFilled) {
      line[i] = EMPTY;
      changed = 1;
    }
  }
  return changed;
}

/**
 * All placements of `clue` consistent with the known cells of `line`, as full
 * EMPTY/FILLED arrays. Returns null when there are more than `cap` placements
 * (enumeration is cut off early, so this stays cheap).
 */
function linePlacements(clue: number[], line: Int8Array, cap: number): Int8Array[] | null {
  const n = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const tailMin = (b: number) => {
    let s = k - b - 1; // mandatory gaps between the remaining blocks
    for (let j = b; j < k; j++) s += clue[j]!;
    return s;
  };
  const rec = (b: number, pos: number): boolean => {
    if (out.length > cap) return false;
    if (b === k) {
      for (let i = pos; i < n; i++) if (line[i] === FILLED) return true;
      out.push(cur.slice());
      return out.length <= cap;
    }
    const L = clue[b]!;
    for (let s = pos; s + tailMin(b) <= n; s++) {
      let filledBefore = false;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) {
          filledBefore = true;
          break;
        }
      }
      if (filledBefore) break; // a later start only extends the empty run past this cell
      let fits = true;
      for (let i = s; i < s + L; i++) {
        if (line[i] === EMPTY) {
          fits = false;
          break;
        }
      }
      if (fits && s + L < n && line[s + L] === FILLED) fits = false; // gap cell must stay empty
      if (fits) {
        for (let i = s; i < s + L; i++) cur[i] = FILLED;
        if (!rec(b + 1, s + L + 1)) return false;
        for (let i = s; i < s + L; i++) cur[i] = EMPTY;
      }
      if (line[s] === FILLED) break; // this block must cover s; a later start leaves it empty
    }
    return true;
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

/**
 * Propagate to a fixed point. Without `seed`, every line starts dirty; with a seed,
 * only the seeded lines do (used for trial grids that differ from an already
 * propagated grid in just a few cells). Returns -1 on contradiction, 0 if solved,
 * 1 if stuck with unknown cells.
 */
function propagate(p: Puzzle, grid: Int8Array, seed?: { rows: number[]; cols: number[] }): number {
  const W = p.width;
  const H = p.height;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const inR = new Uint8Array(H);
  const inC = new Uint8Array(W);
  const stackR: number[] = [];
  const stackC: number[] = [];
  const pushR = (y: number) => {
    if (!inR[y]) {
      inR[y] = 1;
      stackR.push(y);
    }
  };
  const pushC = (x: number) => {
    if (!inC[x]) {
      inC[x] = 1;
      stackC.push(x);
    }
  };
  if (seed) {
    for (const y of seed.rows) pushR(y);
    for (const x of seed.cols) pushC(x);
  } else {
    for (let y = 0; y < H; y++) pushR(y);
    for (let x = 0; x < W; x++) pushC(x);
  }
  while (stackR.length > 0 || stackC.length > 0) {
    while (stackR.length > 0) {
      const y = stackR.pop()!;
      inR[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
      const r = solveLine(p.rows[y]!, rowBuf);
      if (r === -1) return -1;
      if (r === 1) {
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== rowBuf[x]) {
            grid[y * W + x] = rowBuf[x]!;
            pushC(x);
          }
        }
      }
    }
    while (stackC.length > 0) {
      const x = stackC.pop()!;
      inC[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
      const r = solveLine(p.cols[x]!, colBuf);
      if (r === -1) return -1;
      if (r === 1) {
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] !== colBuf[y]) {
            grid[y * W + x] = colBuf[y]!;
            pushR(y);
          }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 1;
  return 0;
}

// Cell probing (singleton consistency): for each unknown cell, try it filled and empty
// with propagation; a value that contradicts is impossible, so the cell is fixed to the
// other value. Repeated until a full pass fixes nothing. The grid must already be
// propagated. Returns -1 on contradiction, 0 if solved, 1 if stuck.
function cellProbe(p: Puzzle, grid: Int8Array, maxPasses: number): number {
  const W = p.width;
  for (let pass = 0; pass < maxPasses; pass++) {
    let changed = 0;
    for (let y = 0; y < p.height; y++) {
      for (let x = 0; x < p.width; x++) {
        const idx = y * W + x;
        if (grid[idx] !== UNKNOWN) continue;
        const filled = grid.slice();
        filled[idx] = FILLED;
        if (propagate(p, filled, { rows: [y], cols: [x] }) === -1) {
          grid[idx] = EMPTY;
          changed++;
          continue;
        }
        const empty = grid.slice();
        empty[idx] = EMPTY;
        if (propagate(p, empty, { rows: [y], cols: [x] }) === -1) {
          grid[idx] = FILLED;
          changed++;
        }
      }
    }
    const r = propagate(p, grid);
    if (r === -1) return -1;
    if (r === 0) return 0;
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 1;
  return 0;
}

// Pick an unknown cell from the row or column with the fewest unknowns (most constrained).
// Only used when no line is a good placement-branching candidate.
function pickCell(p: Puzzle, grid: Int8Array): number {
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < p.height; y++) {
    let count = 0;
    let first = -1;
    for (let x = 0; x < p.width; x++) {
      if (grid[y * p.width + x] === UNKNOWN) {
        if (first < 0) first = x;
        count++;
      }
    }
    if (count > 0 && count < bestCount) {
      bestCount = count;
      best = y * p.width + first;
    }
  }
  for (let x = 0; x < p.width; x++) {
    let count = 0;
    let first = -1;
    for (let y = 0; y < p.height; y++) {
      if (grid[y * p.width + x] === UNKNOWN) {
        if (first < 0) first = y;
        count++;
      }
    }
    if (count > 0 && count < bestCount) {
      bestCount = count;
      best = first * p.width + x;
    }
  }
  return best;
}

let nodes = 0;

function search(p: Puzzle, grid: Int8Array): Int8Array | null {
  if (++nodes > NODE_BUDGET) return null;
  const status = propagate(p, grid);
  if (status === -1) return null;
  if (status === 0) return grid;

  // Branch over the placements of the most constrained line (fewest placements > 1).
  let best: { row: boolean; index: number; placements: Int8Array[] } | null = null;
  const consider = (row: boolean, index: number, clue: number[], line: Int8Array) => {
    let unknowns = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) return;
    const placements = linePlacements(clue, line, PLACEMENT_CAP);
    if (placements === null || placements.length < 2) return;
    if (best === null || placements.length < best.placements.length) {
      best = { row, index, placements };
    }
  };
  const rowBuf = new Int8Array(p.width);
  const colBuf = new Int8Array(p.height);
  for (let y = 0; y < p.height; y++) {
    for (let x = 0; x < p.width; x++) rowBuf[x] = grid[y * p.width + x]!;
    consider(true, y, p.rows[y]!, rowBuf);
  }
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) colBuf[y] = grid[y * p.width + x]!;
    consider(false, x, p.cols[x]!, colBuf);
  }
  if (best !== null) {
    for (const placement of best.placements) {
      const trial = grid.slice();
      if (best.row) {
        for (let x = 0; x < p.width; x++) trial[best.index * p.width + x] = placement[x]!;
      } else {
        for (let y = 0; y < p.height; y++) trial[y * p.width + best.index] = placement[y]!;
      }
      const solved = search(p, trial);
      if (solved) return solved;
    }
    return null;
  }

  const cell = pickCell(p, grid);
  for (const value of [FILLED, EMPTY]) {
    const trial = grid.slice();
    trial[cell] = value;
    const solved = search(p, trial);
    if (solved) return solved;
  }
  return null;
}

// ---------- Stochastic / belief-propagation machinery (added for the loose 60-70 tier) ----------
// The planted grids are i.i.d. noise, so these puzzles have many solutions; the exact
// solver stalls on them. Belief propagation (sum-product over each line's clue, via
// forward-backward DP) finds strong per-cell marginals; coordinate descent polishes the
// MAP grid; decimation (fix the most confident cells, exact-solve the rest) finishes.

function mulberry32(a: number): () => number {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const LC_INF = 30000;
let costF = new Int32Array(0);
let costG = new Int32Array(0);
let costPref = new Int32Array(0);

/** Minimum flips to make `cells` (Uint8Array 0/1) satisfy `clue`. Exact DP, O(n*k). */
function lineCost(cells: Uint8Array, clue: number[]): number {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  const need = (n + 1) * W;
  if (costF.length < need) {
    costF = new Int32Array(need);
    costG = new Int32Array(need);
  }
  if (costPref.length < n + 1) costPref = new Int32Array(n + 1);
  const f = costF;
  const g = costG;
  const pref = costPref;
  pref[0] = 0;
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + cells[i]!;
  f[0] = 0;
  for (let j = 1; j < W; j++) {
    f[j] = LC_INF;
    g[j] = LC_INF;
  }
  for (let i = 1; i <= n; i++) {
    const ci = cells[i - 1] ? 1 : 0;
    const fi = i * W;
    const fim = (i - 1) * W;
    for (let j = 0; j <= k; j++) {
      let best = f[fim + j]!;
      const gj = g[fim + j]!;
      if (gj < best) best = gj;
      f[fi + j] = best + ci;
      if (j >= 1) {
        const L = clue[j - 1]!;
        if (i >= L) {
          const base = f[(i - L) * W + j - 1]!;
          g[fi + j] = base < LC_INF ? base + (L - (pref[i]! - pref[i - L]!)) : LC_INF;
        } else {
          g[fi + j] = LC_INF;
        }
      } else {
        g[fi + j] = LC_INF;
      }
    }
  }
  const a = f[n * W + k]!;
  const b = g[n * W + k]!;
  return a < b ? a : b;
}

let bpF = new Float64Array(0);
let bpFB = new Float64Array(0);
let bpB = new Float64Array(0);
let bpPb = new Float64Array(0);

const BP_NEG = -1e100;
function bpLogAddExp(a: number, b: number): number {
  if (a < BP_NEG / 2) return b;
  if (b < BP_NEG / 2) return a;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

/**
 * Factor-to-variable messages for one line (log-odds of filled vs empty per cell).
 * `lw[i]` is the log-weight of cell i being filled from the perpendicular direction.
 * Messages are clamped to +/-30 (an empty-clue line would otherwise emit -infinity).
 */
function lineMessages(n: number, clue: number[], lw: Float64Array, out: Float64Array): void {
  const k = clue.length;
  const W = k + 1;
  const need = (n + 1) * W;
  if (bpF.length < need) {
    bpF = new Float64Array(need);
    bpFB = new Float64Array(need);
    bpB = new Float64Array(need);
  }
  if (bpPb.length < n + 1) bpPb = new Float64Array(n + 1);
  const F = bpF;
  const FB = bpFB;
  const B = bpB;
  const pb = bpPb;
  for (let i = 0; i < need; i++) {
    F[i] = BP_NEG;
    FB[i] = BP_NEG;
    B[i] = BP_NEG;
  }
  pb[0] = 0;
  for (let i = 0; i < n; i++) pb[i + 1] = pb[i]! + lw[i]!;
  F[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      F[i * W + j] = bpLogAddExp(F[(i - 1) * W + j]!, FB[(i - 1) * W + j]!);
      if (j >= 1) {
        const L = clue[j - 1]!;
        if (i >= L) {
          const base = F[(i - L) * W + j - 1]!;
          FB[i * W + j] = base < BP_NEG / 2 ? BP_NEG : base + (pb[i]! - pb[i - L]!);
        }
      }
    }
  }
  B[n * W + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = B[(i + 1) * W + j]!;
      if (j < k) {
        const L = clue[j]!;
        if (i + L <= n) {
          const block = pb[i + L]! - pb[i]!;
          let suf: number;
          if (i + L < n) suf = B[(i + L + 1) * W + j + 1]!;
          else suf = j + 1 === k ? 0 : BP_NEG;
          if (suf > BP_NEG / 2) v = bpLogAddExp(v, block + suf);
        }
      }
      B[i * W + j] = v;
    }
  }
  for (let p = 0; p < n; p++) {
    let le = BP_NEG;
    for (let j = 0; j <= k; j++) {
      const a = bpLogAddExp(F[p * W + j]!, FB[p * W + j]!);
      const b = B[(p + 1) * W + j]!;
      if (a > BP_NEG / 2 && b > BP_NEG / 2) le = bpLogAddExp(le, a + b);
    }
    let lf = BP_NEG;
    for (let j = 0; j < k; j++) {
      const L = clue[j]!;
      for (let st = Math.max(0, p - L + 1); st <= p && st + L <= n; st++) {
        const a = F[st * W + j]!;
        if (a < BP_NEG / 2) continue;
        const block = (pb[st + L]! - pb[st]!) - lw[p]!;
        let suf: number;
        if (st + L < n) suf = B[(st + L + 1) * W + j + 1]!;
        else suf = j + 1 === k ? 0 : BP_NEG;
        if (suf < BP_NEG / 2) continue;
        lf = bpLogAddExp(lf, a + block + suf);
      }
    }
    let m = lf - le;
    if (m > 30) m = 30;
    if (m < -30) m = -30;
    out[p] = m;
  }
}

/** Run belief propagation. Returns per-cell log-odds messages from rows and columns. */
function runBP(p: Puzzle, iters: number, damp: number): { rowMsg: Float64Array; colMsg: Float64Array } {
  const W = p.width;
  const H = p.height;
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  const newRow = new Float64Array(W * H);
  const newCol = new Float64Array(W * H);
  const lw = new Float64Array(Math.max(W, H));
  const out = new Float64Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lw[x] = colMsg[y * W + x]!;
      lineMessages(W, p.rows[y]!, lw, out);
      for (let x = 0; x < W; x++) newRow[y * W + x] = out[x]!;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lw[y] = rowMsg[y * W + x]!;
      lineMessages(H, p.cols[x]!, lw, out);
      for (let y = 0; y < H; y++) newCol[y * W + x] = out[y]!;
    }
    let maxCh = 0;
    for (let i = 0; i < W * H; i++) {
      const nr = damp * rowMsg[i]! + (1 - damp) * newRow[i]!;
      const nc = damp * colMsg[i]! + (1 - damp) * newCol[i]!;
      const c1 = Math.abs(nr - rowMsg[i]!);
      const c2 = Math.abs(nc - colMsg[i]!);
      if (c1 > maxCh) maxCh = c1;
      if (c2 > maxCh) maxCh = c2;
      rowMsg[i] = nr;
      colMsg[i] = nc;
    }
    if (maxCh < 0.01) break;
  }
  return { rowMsg, colMsg };
}

interface CostState {
  rc: Int32Array;
  cc: Int32Array;
  total: number;
}

/** Per-line min-flip costs of a 0/1 grid. */
function lineCosts(p: Puzzle, grid: Uint8Array): CostState {
  const W = p.width;
  const H = p.height;
  const rc = new Int32Array(H);
  const cc = new Int32Array(W);
  const buf = new Uint8Array(Math.max(W, H));
  let total = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x]!;
    rc[y] = lineCost(buf.subarray(0, W), p.rows[y]!);
    total += rc[y]!;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x]!;
    cc[x] = lineCost(buf.subarray(0, H), p.cols[x]!);
    total += cc[x]!;
  }
  return { rc, cc, total };
}

let dpBuf = new Int32Array(0);
let eBuf = new Int32Array(0);

/** Best valid placement of a line under per-cell filled/empty costs (scaled x1000). */
function bestPlacement(n: number, clue: number[], cf: Int32Array, ce: Int32Array): Uint8Array {
  const k = clue.length;
  const W = k + 1;
  const need = (n + 1) * W;
  if (dpBuf.length < need) {
    dpBuf = new Int32Array(need);
    eBuf = new Int32Array(need);
  }
  const dp = dpBuf;
  const e = eBuf;
  for (let i = 0; i < need; i++) {
    dp[i] = LC_INF;
    e[i] = LC_INF;
  }
  const prefCf = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) prefCf[i + 1] = prefCf[i]! + cf[i]!;
  dp[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const d = dp[i * W + j]!;
      if (d < LC_INF) {
        if (i < n) {
          const v = d + ce[i]!;
          if (v < dp[(i + 1) * W + j]!) dp[(i + 1) * W + j] = v;
        }
        if (j < k) {
          const L = clue[j]!;
          if (i + L <= n) {
            const v = d + (prefCf[i + L]! - prefCf[i]!);
            if (v < e[(i + L) * W + j + 1]!) e[(i + L) * W + j + 1] = v;
          }
        }
      }
      const ev = e[i * W + j]!;
      if (ev < LC_INF && i < n) {
        const v = ev + ce[i]!;
        if (v < dp[(i + 1) * W + j]!) dp[(i + 1) * W + j] = v;
      }
    }
  }
  const out = new Uint8Array(n);
  let i = n;
  let j = k;
  let state = dp[n * W + k]! <= e[n * W + k]! ? 0 : 1;
  while (i > 0) {
    if (state === 1) {
      const L = clue[j - 1]!;
      for (let t = i - L; t < i; t++) out[t] = 1;
      i -= L;
      j -= 1;
      state = 0;
    } else {
      const fromGap = dp[(i - 1) * W + j]! + ce[i - 1]!;
      const fromEnd = e[(i - 1) * W + j]! + ce[i - 1]!;
      out[i - 1] = 0;
      state = fromGap <= fromEnd ? 0 : 1;
      i -= 1;
    }
  }
  return out;
}

/**
 * Re-solve one row to the placement minimizing total min-flip cost (exact coordinate
 * step: the row becomes valid, each column changes in at most one cell). Updates the
 * cost state in place. Returns the true total-cost delta.
 */
function resolveRow(p: Puzzle, grid: Uint8Array, st: CostState, y: number, rng: () => number): number {
  const W = p.width;
  const H = p.height;
  const cf = new Int32Array(W);
  const ce = new Int32Array(W);
  const col = new Uint8Array(H);
  for (let x = 0; x < W; x++) {
    for (let yy = 0; yy < H; yy++) col[yy] = grid[yy * W + x]!;
    col[y] ^= 1;
    const d = lineCost(col, p.cols[x]!) - st.cc[x]!;
    if (grid[y * W + x]) {
      ce[x] = d;
      cf[x] = 0;
    } else {
      cf[x] = d;
      ce[x] = 0;
    }
  }
  const cfS = new Int32Array(W);
  const ceS = new Int32Array(W);
  for (let x = 0; x < W; x++) {
    cfS[x] = cf[x]! * 1000 + ((rng() * 9) | 0);
    ceS[x] = ce[x]! * 1000 + ((rng() * 9) | 0);
  }
  const place = bestPlacement(W, p.rows[y]!, cfS, ceS);
  let delta = -st.rc[y]!;
  for (let x = 0; x < W; x++) {
    const nv = place[x]!;
    if (nv !== grid[y * W + x]) {
      const dd = nv ? cf[x]! : ce[x]!;
      delta += dd;
      st.cc[x] = st.cc[x]! + dd;
      grid[y * W + x] = nv;
    }
  }
  st.rc[y] = 0;
  return delta;
}

function resolveCol(p: Puzzle, grid: Uint8Array, st: CostState, x: number, rng: () => number): number {
  const W = p.width;
  const H = p.height;
  const cf = new Int32Array(H);
  const ce = new Int32Array(H);
  const row = new Uint8Array(W);
  for (let y = 0; y < H; y++) {
    for (let xx = 0; xx < W; xx++) row[xx] = grid[y * W + xx]!;
    row[x] ^= 1;
    const d = lineCost(row, p.rows[y]!) - st.rc[y]!;
    if (grid[y * W + x]) {
      ce[y] = d;
      cf[y] = 0;
    } else {
      cf[y] = d;
      ce[y] = 0;
    }
  }
  const cfS = new Int32Array(H);
  const ceS = new Int32Array(H);
  for (let y = 0; y < H; y++) {
    cfS[y] = cf[y]! * 1000 + ((rng() * 9) | 0);
    ceS[y] = ce[y]! * 1000 + ((rng() * 9) | 0);
  }
  const place = bestPlacement(H, p.cols[x]!, cfS, ceS);
  let delta = -st.cc[x]!;
  for (let y = 0; y < H; y++) {
    const nv = place[y]!;
    if (nv !== grid[y * W + x]) {
      const dd = nv ? cf[y]! : ce[y]!;
      delta += dd;
      st.rc[y] = st.rc[y]! + dd;
      grid[y * W + x] = nv;
    }
  }
  st.cc[x] = 0;
  return delta;
}

function shuffleArr(arr: number[], rng: () => number): number[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = (rng() * (i + 1)) | 0;
    const t = arr[i]!;
    arr[i] = arr[j]!;
    arr[j] = t;
  }
  return arr;
}

/** Coordinate descent: repeatedly re-solve every row and column to its cost-optimal placement. */
function descent(p: Puzzle, grid: Uint8Array, st: CostState, rng: () => number, maxSweeps: number): number {
  const W = p.width;
  const H = p.height;
  const rowOrder = [...Array(H).keys()];
  const colOrder = [...Array(W).keys()];
  let cost = st.total;
  let best = cost;
  let sinceImprove = 0;
  for (let s = 0; s < maxSweeps; s++) {
    shuffleArr(rowOrder, rng);
    for (const y of rowOrder) cost += resolveRow(p, grid, st, y, rng);
    shuffleArr(colOrder, rng);
    for (const x of colOrder) cost += resolveCol(p, grid, st, x, rng);
    if (cost === 0) break;
    // Recompute the true cost (cheap next to a sweep) and stop when stalled.
    const fresh = lineCosts(p, grid);
    st.rc.set(fresh.rc);
    st.cc.set(fresh.cc);
    st.total = fresh.total;
    cost = fresh.total;
    if (cost < best) {
      best = cost;
      sinceImprove = 0;
    } else {
      sinceImprove++;
      if (sinceImprove >= 4) break;
    }
  }
  st.total = cost;
  return cost;
}

/**
 * One decimation attempt: fix every cell whose BP belief is at least `T` in magnitude
 * to the MAP value, then exact-solve the rest. Returns 'solved' (grid filled in place),
 * 'contradiction' (the fixed set is unsatisfiable — try a higher T, i.e. fewer cells),
 * or 'failed' (search budget exhausted — try a lower T, i.e. more cells fixed).
 */
function decimateAttempt(p: Puzzle, rowMsg: Float64Array, colMsg: Float64Array, T: number, grid: Int8Array): 'solved' | 'contradiction' | 'failed' {
  const W = p.width;
  const H = p.height;
  for (let i = 0; i < W * H; i++) {
    const b = rowMsg[i]! + colMsg[i]!;
    grid[i] = Math.abs(b) >= T ? (b > 0 ? FILLED : EMPTY) : UNKNOWN;
  }
  const pr = propagate(p, grid);
  if (pr === -1) return 'contradiction';
  if (pr === 0) return 'solved';
  const cp = cellProbe(p, grid, 50);
  if (cp === -1) return 'contradiction';
  if (cp === 0) return 'solved';
  nodes = 0;
  NODE_BUDGET = 2000;
  const solved = search(p, grid);
  if (solved) {
    grid.set(solved);
    return 'solved';
  }
  return 'failed';
}

function solvePuzzle(p: Puzzle, seed: number): Int8Array {
  const W = p.width;
  const H = p.height;
  const rng = mulberry32(seed);
  // Stage 1: exact propagation.
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  if (propagate(p, grid) === 0) return grid;
  // Stage 2: quick bounded search — the small puzzles solve in a handful of nodes.
  nodes = 0;
  NODE_BUDGET = 50;
  const quick = search(p, grid);
  if (quick) return quick;
  // Fallback: best descent grid seen (lowest min-flip cost).
  let bestFallback: Int8Array | null = null;
  let bestFallbackCost = Infinity;
  // Two BP configurations: the second only runs if the first one's ladder fails.
  for (const [bpIters, damp] of [
    [100, 0.5],
    [150, 0.7],
  ]) {
    // Stage 3: belief propagation -> MAP grid -> coordinate descent.
    const { rowMsg, colMsg } = runBP(p, bpIters, damp);
    const guess = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) guess[i] = rowMsg[i]! + colMsg[i]! > 0 ? 1 : 0;
    const st = lineCosts(p, guess);
    const dcost = descent(p, guess, st, rng, 40);
    if (dcost === 0) {
      const out = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) out[i] = guess[i] === 1 ? FILLED : EMPTY;
      return out;
    }
    if (dcost < bestFallbackCost) {
      bestFallbackCost = dcost;
      bestFallback = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) bestFallback[i] = guess[i] === 1 ? FILLED : EMPTY;
    }
    // Stage 4: decimation ladder. Start at T=30 (validated on the practice set); a
    // contradiction means a confident cell is wrong, so go higher (fewer cells fixed);
    // a failed search means the rest is too open, so go lower (more cells fixed).
    const fixed = new Int8Array(W * H);
    let T = 30;
    const tried = new Set<number>();
    while (!tried.has(T)) {
      tried.add(T);
      const res = decimateAttempt(p, rowMsg, colMsg, T, fixed);
      if (res === 'solved') return fixed;
      if (res === 'contradiction') {
        T += 10;
        if (T > 60) break;
      } else {
        if (T === 30) T = 20;
        else if (T === 20) T = 12;
        else if (T === 12) T = 8;
        else break;
      }
    }
  }
  // Fallback: the best descent grid (scores 0 unless it happens to be valid).
  return bestFallback ?? grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
ids.forEach((id, index) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, 1000 + index);
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
});
