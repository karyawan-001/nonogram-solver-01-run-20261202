// Nonogram solver — exact line DP propagation + probing + marginal-guided DFS.
// Written from scratch for nonogram-solver-01-run-20261202. Deterministic: all
// budgets are work counts (nodes / probe rounds), never the wall clock, so two
// executions on the same set write identical bytes.
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR or /input, writes
// MAKEFUN_OUTPUT_DIR or /output, one solution.txt per instance id).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budgets (deterministic). Tuned so the whole 10-puzzle set stays well
// inside the 60 s wall on one CPU, with room for a harder final set.
const PROBE_ROUNDS_MAX = 60;
const DFS_NODES_SMALL = 600; // side <= 30
const DFS_NODES_MED = 1500; // side <= 50
const DFS_NODES_LARGE = 30000; // side 60..70
const PLACEMENT_LINE_MAX_UNKNOWN = 20; // only count placements for such lines
const BP_ITERS_ROOT = 15; // BP rounds on a cold start (fixed count: deterministic)
const BP_ITERS_NODE = 1; // BP rounds per DFS node, warm-started from the parent
const BP_DAMP = 0.5; // message damping
const BP_EPS = 1e-6; // weight floor so no placement weight underflows to 0
const PLACEMENT_BRANCH_MAX = 64; // branch over whole-line placements when at most this many
const BP_NODE_CAP = 1200; // max BP-phase (non-endgame) DFS nodes per puzzle:
  // bounds the expensive nodes (~8ms each) so one hard puzzle cannot eat
  // the whole 60 s wall; practice needs at most ~460
const ENDGAME_UNKNOWN = 120; // below this many unknowns, use endgame tactics
const COUNT_CAP = 1e12;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.trim().length > 0);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver.
//
// A line has length n and block clue b[0..k-1]. Two DP tables:
//   pref[i][j]: first j blocks fit in cells [0,i), respecting known cells.
//   suf[i][j]:  blocks j..k-1 fit in cells [i,n), respecting known cells.
// A block placed at [s, e) needs its separator cells (s-1, e) empty when
// they exist. From the tables:
//   cell c can be empty  iff exists j: pref[c][j] && suf[c+1][j]
//   cell c can be filled iff exists block j placed at [s, s+b[j]) covering c
//     with the blocks before it fitting in [0,s-1), the blocks after it in
//     [s+b[j]+1, n), both separators empty, and the block cells not
//     known-empty.
// A cell that can only be one value is forced. No consistent placement at
// all means contradiction.
// ---------------------------------------------------------------------------

class LineCtx {
  n: number;
  clue: number[];
  k: number;
  pref: Int8Array;
  suf: Int8Array;
  prefC: Float64Array;
  sufC: Float64Array;
  diff: Int32Array;
  fdiff: Float64Array;
  emptyPref: Int32Array;
  wProd: Float64Array;
  wZero: Int32Array;

  constructor(n: number, clue: number[]) {
    this.n = n;
    this.clue = clue;
    this.k = clue.length;
    const size = (n + 1) * (clue.length + 1);
    this.pref = new Int8Array(size);
    this.suf = new Int8Array(size);
    this.prefC = new Float64Array(size);
    this.sufC = new Float64Array(size);
    this.diff = new Int32Array(n + 1);
    this.fdiff = new Float64Array(n + 1);
    this.emptyPref = new Int32Array(n + 1);
    this.wProd = new Float64Array(n + 1);
    this.wZero = new Int32Array(n + 1);
  }

  // Prefix counts of known-empty cells: block [s,e) holds no known-empty
  // cell iff emptyPref[e] - emptyPref[s] === 0. Recomputed per call.
  private fillEmptyPref(line: Int8Array): void {
    const ep = this.emptyPref;
    ep[0] = 0;
    for (let i = 0; i < this.n; i++) ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
  }

  // Fill pref/suf (boolean) for the current known cells in `line`.
  private buildBool(line: Int8Array): void {
    this.fillEmptyPref(line);
    const n = this.n;
    const k = this.k;
    const clue = this.clue;
    const pref = this.pref;
    const suf = this.suf;
    const W = k + 1;
    pref.fill(0);
    suf.fill(0);
    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
      const base = i * W;
      const prev = (i - 1) * W;
      for (let j = 0; j <= k; j++) {
        let v = 0;
        // Cell i-1 empty.
        if (line[i - 1] !== FILLED && pref[prev + j]) v = 1;
        // Block j-1 ends at i-1.
        if (j >= 1) {
          const b = clue[j - 1];
          const s = i - b;
          if (s >= 0 && (s === 0 || line[s - 1] !== FILLED)) {
            const before = s === 0 ? (j - 1 === 0 ? 1 : 0) : pref[(s - 1) * W + (j - 1)];
            if (before && this.emptyPref[i] - this.emptyPref[s] === 0) v = 1;
          }
        }
        pref[base + j] = v;
      }
    }
    suf[n * W + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * W;
      for (let j = k; j >= 0; j--) {
        let v = 0;
        // Cell i empty.
        if (line[i] !== FILLED && suf[(i + 1) * W + j]) v = 1;
        // Block j starts at i.
        if (j < k) {
          const b = clue[j];
          const e = i + b;
          if (e <= n && (e === n || line[e] !== FILLED)) {
            const after = e === n ? (j + 1 === k ? 1 : 0) : suf[(e + 1) * W + (j + 1)];
            if (after && this.emptyPref[e] - this.emptyPref[i] === 0) v = 1;
          }
        }
        suf[base + j] = v;
      }
    }
  }

  // Solve one line in place. Returns 1 if cells changed, 0 if nothing
  // changed, -1 on contradiction.
  solve(line: Int8Array): number {
    const n = this.n;
    const k = this.k;
    const clue = this.clue;
    const W = k + 1;
    this.buildBool(line);
    if (!this.pref[n * W + k]) return -1;
    const pref = this.pref;
    const suf = this.suf;
    const diff = this.diff;
    diff.fill(0);
    // Possibly-filled cells, via range adds over every consistent block slot.
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        const e = s + b;
        const before = s === 0 ? (j === 0 ? 1 : 0) : pref[(s - 1) * W + j];
        if (!before) continue;
        if (s > 0 && line[s - 1] === FILLED) continue;
        const after = e === n ? (j + 1 === k ? 1 : 0) : suf[(e + 1) * W + (j + 1)];
        if (!after) continue;
        if (e < n && line[e] === FILLED) continue;
        if (this.emptyPref[e] - this.emptyPref[s] > 0) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let changed = 0;
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += diff[c];
      if (line[c] !== UNKNOWN) continue;
      const canFill = run > 0;
      let canEmpty = false;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (pref[c * W + j] && suf[(c + 1) * W + j]) { canEmpty = true; break; }
        }
      }
      if (!canFill && !canEmpty) return -1;
      if (!canFill) { line[c] = EMPTY; changed++; }
      else if (!canEmpty) { line[c] = FILLED; changed++; }
    }
    return changed ? 1 : 0;
  }

  // Number of placements consistent with the known cells, capped at
  // COUNT_CAP. Cheap forward-only DP; used to pick the line to branch on.
  countPlacements(line: Int8Array): number {
    this.fillEmptyPref(line);
    const n = this.n;
    const k = this.k;
    const clue = this.clue;
    const W = k + 1;
    const prefC = this.prefC;
    prefC.fill(0);
    prefC[0] = 1;
    for (let i = 1; i <= n; i++) {
      const base = i * W;
      const prev = (i - 1) * W;
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += prefC[prev + j];
        if (j >= 1) {
          const b = clue[j - 1];
          const s = i - b;
          if (s >= 0 && (s === 0 || line[s - 1] !== FILLED)) {
            const before = s === 0 ? (j - 1 === 0 ? 1 : 0) : prefC[(s - 1) * W + (j - 1)];
            if (before && this.emptyPref[i] - this.emptyPref[s] === 0) v += before;
          }
        }
        prefC[base + j] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    return prefC[n * W + k];
  }

  // Belief-propagation message from this line factor to each of its cells.
  // wF[c]/wE[c] are the incoming weights for cell c (the message the
  // crossing line factor sends: probability the cell is filled / empty).
  // Known cells must carry 0/1 weights. Returns P(filled) per cell, or
  // null when no placement is consistent with the known cells.
  // The message for a cell excludes that cell's own incoming weight
  // (the cavity), so it is the factor's own opinion about the cell.
  weightedMessages(line: Int8Array, wF: Float64Array, wE: Float64Array): Float64Array | null {
    this.fillEmptyPref(line);
    const n = this.n;
    const k = this.k;
    const clue = this.clue;
    const W = k + 1;
    const prefW = this.prefC;
    const sufW = this.sufC;
    // Prefix products of wF (zeros excluded, counted separately) so a
    // block's weight is O(1). Scratch buffers, reused across calls.
    const prefProd = this.wProd;
    const zeroCnt = this.wZero;
    prefProd[0] = 1;
    for (let i = 0; i < n; i++) {
      zeroCnt[i + 1] = zeroCnt[i] + (wF[i] === 0 ? 1 : 0);
      prefProd[i + 1] = prefProd[i] * (wF[i] === 0 ? 1 : wF[i]);
    }
    const blockW = (s: number, e: number): number => {
      if (zeroCnt[e] - zeroCnt[s] > 0) return 0;
      return prefProd[e] / prefProd[s];
    };
    prefW.fill(0);
    sufW.fill(0);
    prefW[0] = 1;
    for (let i = 1; i <= n; i++) {
      const base = i * W;
      const prev = (i - 1) * W;
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += prefW[prev + j] * wE[i - 1];
        if (j >= 1) {
          const b = clue[j - 1];
          const s = i - b;
          if (s >= 0 && (s === 0 || line[s - 1] !== FILLED)) {
            const before = s === 0 ? (j - 1 === 0 ? 1 : 0) : prefW[(s - 1) * W + (j - 1)];
            if (before > 0) {
              const sepW = s === 0 ? 1 : wE[s - 1];
              const bw = blockW(s, i);
              if (sepW > 0 && bw > 0 && this.emptyPref[i] - this.emptyPref[s] === 0) {
                v += before * sepW * bw;
              }
            }
          }
        }
        prefW[base + j] = v;
      }
    }
    if (prefW[n * W + k] === 0) return null;
    sufW[n * W + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * W;
      for (let j = k; j >= 0; j--) {
        let v = 0;
        if (line[i] !== FILLED) v += sufW[(i + 1) * W + j] * wE[i];
        if (j < k) {
          const b = clue[j];
          const e = i + b;
          if (e <= n && (e === n || line[e] !== FILLED)) {
            const after = e === n ? (j + 1 === k ? 1 : 0) : sufW[(e + 1) * W + (j + 1)];
            if (after > 0) {
              const sepW = e === n ? 1 : wE[e];
              const bw = blockW(i, e);
              if (sepW > 0 && bw > 0 && this.emptyPref[e] - this.emptyPref[i] === 0) {
                v += after * sepW * bw;
              }
            }
          }
        }
        sufW[base + j] = v;
      }
    }
    const fdiff = this.fdiff;
    fdiff.fill(0);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        const e = s + b;
        const before = s === 0 ? (j === 0 ? 1 : 0) : prefW[(s - 1) * W + j];
        if (before === 0) continue;
        if (s > 0 && line[s - 1] === FILLED) continue;
        const after = e === n ? (j + 1 === k ? 1 : 0) : sufW[(e + 1) * W + (j + 1)];
        if (after === 0) continue;
        if (e < n && line[e] === FILLED) continue;
        const sepBefore = s === 0 ? 1 : wE[s - 1];
        const sepAfter = e === n ? 1 : wE[e];
        const bw = blockW(s, e);
        if (sepBefore === 0 || sepAfter === 0 || bw === 0) continue;
        if (this.emptyPref[e] - this.emptyPref[s] > 0) continue;
        const val = before * sepBefore * bw * sepAfter * after;
        fdiff[s] += val;
        fdiff[e] -= val;
      }
    }
    const out = new Float64Array(n);
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += fdiff[c];
      if (line[c] === FILLED) { out[c] = 1; continue; }
      if (line[c] === EMPTY) { out[c] = 0; continue; }
      let emptyWays = 0;
      for (let j = 0; j <= k; j++) {
        emptyWays += prefW[c * W + j] * sufW[(c + 1) * W + j];
      }
      const filledWays = wF[c] > 0 ? Math.max(0, run) / wF[c] : 0;
      const total = filledWays + emptyWays;
      let p = total > 0 ? filledWays / total : 0.5;
      if (Number.isNaN(p)) p = 0.5;
      // Clean up floating-point residue from the range-add telescoping:
      // a value this small is a structural 0, not a real probability.
      // (Returning it unclamped matters: clamping residue up to 1e-4
      // would badly distort the downstream weights.) Note the run sum can
      // come out a hair negative from rounding, hence the max(0, run).
      if (p < 1e-12) p = 0;
      else if (p > 1 - 1e-12) p = 1;
      out[c] = p;
    }
    return out;
  }

  // Exact placement counts (capped) and per-cell filled probability, for
  // branching decisions. Only called on lines that still have unknowns.
  // Returns null when the line is contradictory.
  marginals(line: Int8Array): Float64Array | null {
    this.fillEmptyPref(line);
    const n = this.n;
    const k = this.k;
    const clue = this.clue;
    const W = k + 1;
    const prefC = this.prefC;
    const sufC = this.sufC;
    prefC.fill(0);
    sufC.fill(0);
    prefC[0] = 1;
    for (let i = 1; i <= n; i++) {
      const base = i * W;
      const prev = (i - 1) * W;
      for (let j = 0; j <= k; j++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += prefC[prev + j];
        if (j >= 1) {
          const b = clue[j - 1];
          const s = i - b;
          if (s >= 0 && (s === 0 || line[s - 1] !== FILLED)) {
            const before = s === 0 ? (j - 1 === 0 ? 1 : 0) : prefC[(s - 1) * W + (j - 1)];
            if (before && this.emptyPref[i] - this.emptyPref[s] === 0) v += before;
          }
        }
        prefC[base + j] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    if (prefC[n * W + k] === 0) return null;
    sufC[n * W + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * W;
      for (let j = k; j >= 0; j--) {
        let v = 0;
        if (line[i] !== FILLED) v += sufC[(i + 1) * W + j];
        if (j < k) {
          const b = clue[j];
          const e = i + b;
          if (e <= n && (e === n || line[e] !== FILLED)) {
            const after = e === n ? (j + 1 === k ? 1 : 0) : sufC[(e + 1) * W + (j + 1)];
            if (after && this.emptyPref[e] - this.emptyPref[i] === 0) v += after;
          }
        }
        sufC[base + j] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    const fdiff = this.fdiff;
    fdiff.fill(0);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        const e = s + b;
        const before = s === 0 ? (j === 0 ? 1 : 0) : prefC[(s - 1) * W + j];
        if (!before) continue;
        if (s > 0 && line[s - 1] === FILLED) continue;
        const after = e === n ? (j + 1 === k ? 1 : 0) : sufC[(e + 1) * W + (j + 1)];
        if (!after) continue;
        if (e < n && line[e] === FILLED) continue;
        if (this.emptyPref[e] - this.emptyPref[s] > 0) continue;
        const val = before * after;
        fdiff[s] += val;
        fdiff[e] -= val;
      }
    }
    const out = new Float64Array(n);
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += fdiff[c];
      let emptyWays = 0;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          emptyWays += prefC[c * W + j] * sufC[(c + 1) * W + j];
        }
      }
      const total = run + emptyWays;
      out[c] = total > 0 ? run / total : 0.5;
    }
    return out;
  }
}

// Enumerate up to `cap` placements of a line consistent with its known
// cells. A placement is an Int8Array of 0/1 over the line. Deterministic
// order: blocks placed left to right, earliest start first.
function enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] {
  const n = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  // suffixMin[bi] = cells needed for blocks bi..k-1 including separators.
  const suffixMin = new Array<number>(k + 1).fill(0);
  for (let bi = k - 1; bi >= 0; bi--) {
    suffixMin[bi] = suffixMin[bi + 1] + clue[bi] + (bi + 1 < k ? 1 : 0);
  }
  function rec(bi: number, pos: number): void {
    if (out.length >= cap) return;
    // The cell just before pos is the separator after the previous block.
    if (bi > 0 && line[pos - 1] === FILLED) return;
    if (bi === k) {
      for (let t = pos; t < n; t++) if (line[t] === FILLED) return;
      out.push(Int8Array.from(cur));
      return;
    }
    const b = clue[bi];
    const lastStart = n - suffixMin[bi];
    for (let s = pos; s <= lastStart; s++) {
      // Cells [pos, s) must be empty-able (separator + gap).
      let gapOk = true;
      for (let t = pos; t < s; t++) {
        if (line[t] === FILLED) { gapOk = false; break; }
      }
      if (!gapOk) break; // a filled cell further right cannot be skipped either
      let blockOk = true;
      for (let t = s; t < s + b; t++) {
        if (line[t] === EMPTY) { blockOk = false; break; }
      }
      if (!blockOk) continue;
      for (let t = s; t < s + b; t++) cur[t] = 1;
      rec(bi + 1, s + b + 1);
      for (let t = s; t < s + b; t++) cur[t] = 0;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid solver: propagation queue + probing + DFS.
// ---------------------------------------------------------------------------

class Solver {
  width: number;
  height: number;
  rowCtx: LineCtx[];
  colCtx: LineCtx[];
  lineBuf: Int8Array;
  nodes: number;
  bpNodes: number;
  nodeCap: number;

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.rowCtx = p.rows.map((c) => new LineCtx(p.width, c));
    this.colCtx = p.cols.map((c) => new LineCtx(p.height, c));
    this.lineBuf = new Int8Array(Math.max(p.width, p.height));
    this.nodes = 0;
    this.bpNodes = 0;
    const side = Math.max(p.width, p.height);
    this.nodeCap = side <= 30 ? DFS_NODES_SMALL : side <= 50 ? DFS_NODES_MED : DFS_NODES_LARGE;
  }

  private readRow(cells: Int8Array, y: number): Int8Array {
    const buf = this.lineBuf;
    const base = y * this.width;
    for (let x = 0; x < this.width; x++) buf[x] = cells[base + x];
    return buf;
  }

  private writeRow(cells: Int8Array, y: number, buf: Int8Array): boolean {
    const base = y * this.width;
    let changed = false;
    for (let x = 0; x < this.width; x++) {
      if (cells[base + x] !== buf[x]) { cells[base + x] = buf[x]; changed = true; }
    }
    return changed;
  }

  private readCol(cells: Int8Array, x: number): Int8Array {
    const buf = this.lineBuf;
    for (let y = 0; y < this.height; y++) buf[y] = cells[y * this.width + x];
    return buf;
  }

  private writeCol(cells: Int8Array, x: number, buf: Int8Array): boolean {
    let changed = false;
    for (let y = 0; y < this.height; y++) {
      const i = y * this.width + x;
      if (cells[i] !== buf[y]) { cells[i] = buf[y]; changed = true; }
    }
    return changed;
  }

  // Propagate to a fixed point. `dirtyR`/`dirtyC` start the queue. Returns
  // false on contradiction.
  propagate(cells: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): boolean {
    const q: number[] = [];
    for (let y = 0; y < this.height; y++) if (dirtyR[y]) q.push(y);
    for (let x = 0; x < this.width; x++) if (dirtyC[x]) q.push(this.height + x);
    dirtyR.fill(0);
    dirtyC.fill(0);
    let head = 0;
    while (head < q.length) {
      const id = q[head++];
      if (id < this.height) {
        const y = id;
        dirtyR[y] = 0;
        const buf = this.readRow(cells, y);
        const r = this.rowCtx[y].solve(buf);
        if (r < 0) return false;
        if (r > 0) {
          // Which cells changed: mark their columns dirty.
          for (let x = 0; x < this.width; x++) {
            if (cells[y * this.width + x] !== buf[x]) {
              if (!dirtyC[x]) { dirtyC[x] = 1; q.push(this.height + x); }
            }
          }
          this.writeRow(cells, y, buf);
        }
      } else {
        const x = id - this.height;
        dirtyC[x] = 0;
        const buf = this.readCol(cells, x);
        const r = this.colCtx[x].solve(buf);
        if (r < 0) return false;
        if (r > 0) {
          for (let y = 0; y < this.height; y++) {
            if (cells[y * this.width + x] !== buf[y]) {
              if (!dirtyR[y]) { dirtyR[y] = 1; q.push(y); }
            }
          }
          this.writeCol(cells, x, buf);
        }
      }
    }
    return true;
  }

  private isSolved(cells: Int8Array): boolean {
    for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) return false;
    return true;
  }

  private countUnknownLine(cells: Int8Array, isRow: boolean, idx: number): number {
    let n = 0;
    if (isRow) {
      const base = idx * this.width;
      for (let x = 0; x < this.width; x++) if (cells[base + x] === UNKNOWN) n++;
    } else {
      for (let y = 0; y < this.height; y++) if (cells[y * this.width + idx] === UNKNOWN) n++;
    }
    return n;
  }

  // Loopy belief propagation over the row/column factor graph, on the
  // current partial grid. Each line factor sends every cell the exact
  // weighted-placement message (weightedMessages), using the crossing
  // factor's message as the cell's weight. After a fixed number of damped
  // rounds, the combined belief per cell is returned (1/0 for known
  // cells). Returns null when a line has no consistent placement.
  // Deterministic: fixed iteration count, fixed orders, no clock.
  private runBP(
    cells: Int8Array,
    iters: number,
    rowInit: Float64Array | null,
    colInit: Float64Array | null,
  ): { belief: Float64Array; rowMsg: Float64Array; colMsg: Float64Array } | null {
    const W = this.width;
    const H = this.height;
    // Warm start: continue from the parent's messages (copied, so siblings
    // never see each other's updates). Cold start is flat 0.5.
    const rowMsg = rowInit ? Float64Array.from(rowInit) : new Float64Array(W * H).fill(0.5);
    const colMsg = colInit ? Float64Array.from(colInit) : new Float64Array(W * H).fill(0.5);
    const wF = new Float64Array(Math.max(W, H));
    const wE = new Float64Array(Math.max(W, H));
    for (let it = 0; it < iters; it++) {
      // Rows: weights are the column messages.
      for (let y = 0; y < H; y++) {
        const base = y * W;
        const buf = this.readRow(cells, y);
        for (let x = 0; x < W; x++) {
          const v = cells[base + x];
          if (v === FILLED) { wF[x] = 1; wE[x] = 0; }
          else if (v === EMPTY) { wF[x] = 0; wE[x] = 1; }
          else {
            const p = colMsg[base + x];
            const q = p < BP_EPS ? BP_EPS : p > 1 - BP_EPS ? 1 - BP_EPS : p;
            wF[x] = q;
            wE[x] = 1 - q;
          }
        }
        const m = this.rowCtx[y].weightedMessages(buf, wF.subarray(0, W), wE.subarray(0, W));
        if (!m) return null;
        for (let x = 0; x < W; x++) {
          const idx = base + x;
          if (cells[idx] === FILLED) rowMsg[idx] = 1;
          else if (cells[idx] === EMPTY) rowMsg[idx] = 0;
          else rowMsg[idx] = BP_DAMP * rowMsg[idx] + (1 - BP_DAMP) * m[x];
        }
      }
      // Columns: weights are the row messages.
      for (let x = 0; x < W; x++) {
        const buf = this.readCol(cells, x);
        for (let y = 0; y < H; y++) {
          const v = cells[y * W + x];
          if (v === FILLED) { wF[y] = 1; wE[y] = 0; }
          else if (v === EMPTY) { wF[y] = 0; wE[y] = 1; }
          else {
            const p = rowMsg[y * W + x];
            const q = p < BP_EPS ? BP_EPS : p > 1 - BP_EPS ? 1 - BP_EPS : p;
            wF[y] = q;
            wE[y] = 1 - q;
          }
        }
        const m = this.colCtx[x].weightedMessages(buf, wF.subarray(0, H), wE.subarray(0, H));
        if (!m) return null;
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          if (cells[idx] === FILLED) colMsg[idx] = 1;
          else if (cells[idx] === EMPTY) colMsg[idx] = 0;
          else colMsg[idx] = BP_DAMP * colMsg[idx] + (1 - BP_DAMP) * m[y];
        }
      }
    }
    const belief = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const v = cells[i];
      if (v === FILLED) { belief[i] = 1; continue; }
      if (v === EMPTY) { belief[i] = 0; continue; }
      const r = rowMsg[i];
      const c = colMsg[i];
      const num = r * c;
      const den = num + (1 - r) * (1 - c);
      belief[i] = den > 0 ? num / den : 0.5;
    }
    return { belief, rowMsg, colMsg };
  }

  // One probing round: take the line with the fewest unknown cells and try
  // both values for each of its unknown cells on a scratch copy. A value
  // that contradicts forces the other value in the real grid.
  // Returns 1 solved, 2 progress made, 0 no progress, -1 contradiction
  // (should not happen).
  private probeRound(cells: Int8Array): number {
    // Pick most constrained line (fewest unknowns, rows first, lowest index).
    let bestIsRow = true;
    let bestIdx = 0;
    let bestN = Infinity;
    for (let y = 0; y < this.height; y++) {
      const n = this.countUnknownLine(cells, true, y);
      if (n > 0 && n < bestN) { bestN = n; bestIsRow = true; bestIdx = y; }
    }
    for (let x = 0; x < this.width; x++) {
      const n = this.countUnknownLine(cells, false, x);
      if (n > 0 && n < bestN) { bestN = n; bestIsRow = false; bestIdx = x; }
    }
    if (bestN === Infinity) return this.isSolved(cells) ? 1 : -1;
    const cells2 = new Int8Array(cells.length);
    const dR = new Uint8Array(this.height);
    const dC = new Uint8Array(this.width);
    const tryCells: number[] = [];
    if (bestIsRow) {
      const base = bestIdx * this.width;
      for (let x = 0; x < this.width; x++) if (cells[base + x] === UNKNOWN) tryCells.push(base + x);
    } else {
      for (let y = 0; y < this.height; y++) {
        const i = y * this.width + bestIdx;
        if (cells[i] === UNKNOWN) tryCells.push(i);
      }
    }
    for (const idx of tryCells) {
      if (cells[idx] !== UNKNOWN) continue;
      for (const v of [EMPTY, FILLED] as const) {
        cells2.set(cells);
        cells2[idx] = v;
        dR.fill(0);
        dC.fill(0);
        dR[Math.floor(idx / this.width)] = 1;
        dC[idx % this.width] = 1;
        if (!this.propagate(cells2, dR, dC)) {
          // v contradicts: force the other value.
          const other = v === EMPTY ? FILLED : EMPTY;
          cells[idx] = other;
          const aR = new Uint8Array(this.height);
          const aC = new Uint8Array(this.width);
          aR[Math.floor(idx / this.width)] = 1;
          aC[idx % this.width] = 1;
          if (!this.propagate(cells, aR, aC)) return -1;
          if (this.isSolved(cells)) return 1;
          return 2; // progress made; caller re-runs from the top
        }
        if (this.isSolved(cells2)) {
          cells.set(cells2);
          return 1;
        }
      }
    }
    return 0;
  }

  // Depth-first search with marginal-guided branching. `cells` is the
  // working grid; `dR`/`dC` are the lines dirty from the last assignment.
  // Returns a solved grid or null.
  private dfs(
    cells: Int8Array,
    dR: Uint8Array,
    dC: Uint8Array,
    rowMsg: Float64Array | null,
    colMsg: Float64Array | null,
  ): Int8Array | null {
    this.nodes++;
    if (this.nodes > this.nodeCap) return null;
    if (!this.propagate(cells, dR, dC)) return null;
    if (this.isSolved(cells)) return cells;
    // How many cells are still unknown: decides the tactics. Above the
    // threshold, fresh BP beliefs at every node, warm-started from the
    // parent's messages (a few damped rounds suffice), and the search
    // follows the current marginals (decimation order). At or below it
    // (the endgame), beliefs are near 0.5 and uninformative, so skip the
    // BP refresh and branch over whole-line placements instead, which
    // assigns many of the few remaining cells at once. Budgets stay
    // deterministic (node counts, fixed iteration counts).
    let unknowns = 0;
    for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) unknowns++;
    const endgame = unknowns <= ENDGAME_UNKNOWN;
    let bp: { belief: Float64Array; rowMsg: Float64Array; colMsg: Float64Array } | null = null;
    let beliefs: Float64Array | null = null;
    if (!endgame) {
      this.bpNodes++;
      if (this.bpNodes > BP_NODE_CAP) return null;
      bp = this.runBP(cells, rowMsg === null ? BP_ITERS_ROOT : BP_ITERS_NODE, rowMsg, colMsg);
      if (!bp) return null;
      beliefs = bp.belief;
    }
    // Branch choice: the line with the fewest consistent placements
    // (among lines with few unknowns). When that count is small, branch
    // over whole placements of the line — each assigns many cells at once.
    // Otherwise fall back to branching on a single cell, guided by exact
    // placement marginals (cell closest to 50/50 in that line).
    // Branch-line choice. In the endgame, take the line with the FEWEST
    // consistent placements among the lines with the fewest unknowns
    // (smallest branching factor): count placements for the top few
    // candidates and keep the minimum. Outside the endgame this block
    // only finds the most constrained line for the cell fallback.
    const cands: { isRow: boolean; idx: number; n: number }[] = [];
    for (let y = 0; y < this.height; y++) {
      const n = this.countUnknownLine(cells, true, y);
      if (n > 0) cands.push({ isRow: true, idx: y, n });
    }
    for (let x = 0; x < this.width; x++) {
      const n = this.countUnknownLine(cells, false, x);
      if (n > 0) cands.push({ isRow: false, idx: x, n });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => (a.n - b.n) || ((a.isRow ? 0 : 1) - (b.isRow ? 0 : 1)) || (a.idx - b.idx));
    let bestIsRow = cands[0].isRow;
    let bestIdx = cands[0].idx;
    let bestN = cands[0].n;
    let placements: Int8Array[] | null = null;
    if (endgame) {
      let bestCount = Infinity;
      const top = cands.slice(0, 8);
      for (const cand of top) {
        if (cand.n > PLACEMENT_LINE_MAX_UNKNOWN) break;
        const buf = cand.isRow ? this.readRow(cells, cand.idx) : this.readCol(cells, cand.idx);
        const ctx = cand.isRow ? this.rowCtx[cand.idx] : this.colCtx[cand.idx];
        const count = ctx.countPlacements(buf);
        if (count < bestCount) {
          bestCount = count;
          bestIsRow = cand.isRow;
          bestIdx = cand.idx;
          bestN = cand.n;
        }
        if (bestCount <= 2) break;
      }
      if (bestCount > 1 && bestCount <= PLACEMENT_BRANCH_MAX) {
        const buf = bestIsRow ? this.readRow(cells, bestIdx) : this.readCol(cells, bestIdx);
        const ctx = bestIsRow ? this.rowCtx[bestIdx] : this.colCtx[bestIdx];
        // NOTE: buf is the shared lineBuf of length max(W,H); slice it to
        // this line's real length, or stale tail cells corrupt the result.
        const len = bestIsRow ? this.width : this.height;
        placements = enumeratePlacements(buf.subarray(0, len), ctx.clue, PLACEMENT_BRANCH_MAX);
      }
    }
    if (placements && placements.length > 1) {
      // Order placements by agreement with the BP beliefs (falling back
      // to the line's exact marginals when BP is unavailable): most
      // probable first (log-likelihood), ties keep enumeration order.
      let m: Float64Array | null = null;
      if (!beliefs) {
        const buf = bestIsRow ? this.readRow(cells, bestIdx) : this.readCol(cells, bestIdx);
        const ctx = bestIsRow ? this.rowCtx[bestIdx] : this.colCtx[bestIdx];
        m = ctx.marginals(buf);
      }
      const scored = placements.map((pl, i) => {
        let s = 0;
        for (let c = 0; c < pl.length; c++) {
          let p: number;
          if (beliefs) {
            const idx = bestIsRow ? bestIdx * this.width + c : c * this.width + bestIdx;
            p = beliefs[idx];
          } else {
            p = m ? m[c] : 0.5;
          }
          p = Math.min(0.999999, Math.max(0.000001, p));
          s += pl[c] ? Math.log(p) : Math.log(1 - p);
        }
        return { pl, s, i };
      });
      scored.sort((a, b) => (b.s - a.s) || (a.i - b.i));
      for (const { pl } of scored) {
        const next = new Int8Array(cells);
        const nR = new Uint8Array(this.height);
        const nC = new Uint8Array(this.width);
        if (bestIsRow) {
          const base = bestIdx * this.width;
          for (let x = 0; x < this.width; x++) {
            if (next[base + x] !== pl[x]) {
              next[base + x] = pl[x];
              nC[x] = 1; // only columns whose cell actually changed
            }
          }
          nR[bestIdx] = 1;
        } else {
          for (let y = 0; y < this.height; y++) {
            const idx = y * this.width + bestIdx;
            if (next[idx] !== pl[y]) {
              next[idx] = pl[y];
              nR[y] = 1; // only rows whose cell actually changed
            }
          }
          nC[bestIdx] = 1;
        }
        const got = this.dfs(next, nR, nC, bp ? bp.rowMsg : rowMsg, bp ? bp.colMsg : colMsg);
        if (got) return got;
        if (this.nodes > this.nodeCap) return null;
      }
      return null;
    }
    // Single-cell branching fallback. With BP beliefs, branch on the
    // most certain unknown cell (decimation order), trying its likely
    // value first. Without beliefs, use the most constrained line's
    // marginals as before.
    let branchIdx = -1;
    let branchFirst: number = FILLED;
    if (beliefs) {
      let bestCert = -1;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] !== UNKNOWN) continue;
        const cert = Math.abs(beliefs[i] - 0.5);
        if (cert > bestCert) {
          bestCert = cert;
          branchIdx = i;
          branchFirst = beliefs[i] >= 0.5 ? FILLED : EMPTY;
        }
      }
    } else if (bestIsRow) {
      const buf = this.readRow(cells, bestIdx);
      const m = this.rowCtx[bestIdx].marginals(buf);
      let bestScore = Infinity;
      for (let x = 0; x < this.width; x++) {
        if (buf[x] !== UNKNOWN) continue;
        const p = m ? m[x] : 0.5;
        const s = Math.abs(p - 0.5);
        if (s < bestScore) {
          bestScore = s;
          branchIdx = bestIdx * this.width + x;
          branchFirst = p >= 0.5 ? FILLED : EMPTY;
        }
      }
    } else {
      const buf = this.readCol(cells, bestIdx);
      const m = this.colCtx[bestIdx].marginals(buf);
      let bestScore = Infinity;
      for (let y = 0; y < this.height; y++) {
        if (buf[y] !== UNKNOWN) continue;
        const p = m ? m[y] : 0.5;
        const s = Math.abs(p - 0.5);
        if (s < bestScore) {
          bestScore = s;
          branchIdx = y * this.width + bestIdx;
          branchFirst = p >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (branchIdx < 0) return null;
    const second = branchFirst === FILLED ? EMPTY : FILLED;
    for (const v of [branchFirst, second]) {
      const next = new Int8Array(cells);
      next[branchIdx] = v;
      const nR = new Uint8Array(this.height);
      const nC = new Uint8Array(this.width);
      nR[Math.floor(branchIdx / this.width)] = 1;
      nC[branchIdx % this.width] = 1;
      const got = this.dfs(next, nR, nC, bp ? bp.rowMsg : rowMsg, bp ? bp.colMsg : colMsg);
      if (got) return got;
      if (this.nodes > this.nodeCap) return null;
    }
    return null;
  }

  solve(p: Puzzle): Int8Array {
    const cells = new Int8Array(p.width * p.height).fill(UNKNOWN);
    const dR = new Uint8Array(this.height);
    const dC = new Uint8Array(this.width);
    for (let y = 0; y < this.height; y++) dR[y] = 1;
    for (let x = 0; x < this.width; x++) dC[x] = 1;
    if (!this.propagate(cells, dR, dC)) return cells;
    if (this.isSolved(cells)) return cells;
    for (let round = 0; round < PROBE_ROUNDS_MAX; round++) {
      const r = this.probeRound(cells);
      if (r === 1) return cells;
      if (r === -1) return cells;
      if (r === 2) continue; // progress: probe again from the new state
      break; // r === 0: nothing found, go to DFS
    }
    // DFS from the current (propagated + probed) grid; it re-runs BP at
    // every node for fresh branching beliefs.
    this.nodes = 0;
    this.bpNodes = 0;
    const allR = new Uint8Array(this.height);
    const allC = new Uint8Array(this.width);
    for (let y = 0; y < this.height; y++) allR[y] = 1;
    for (let x = 0; x < this.width; x++) allC[x] = 1;
    const solved = this.dfs(new Int8Array(cells), allR, allC, null, null);
    if (solved) return solved;
    return cells;
  }
}

function gridToText(cells: Int8Array, width: number, height: number): string {
  const out: string[] = [];
  for (let y = 0; y < height; y++) {
    let line = '';
    for (let x = 0; x < width; x++) {
      const v = cells[y * width + x];
      line += v === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const solver = new Solver(puzzle);
    const cells = solver.solve(puzzle);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridToText(cells, puzzle.width, puzzle.height));
  }
}

main();
