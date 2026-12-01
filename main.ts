// Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver"
// bounty (rubiks-cube-solver-01-run-20261129).
//
// The solver is an original, dependency-free TypeScript implementation of
// Herbert Kociemba's two-phase algorithm, written from the published
// algorithm description:
//
//   Phase 1 searches (IDA*) over the coordinates twist / flip / slice for a
//   move sequence that brings the cube into the subgroup
//   G1 = <U, D, R2, L2, F2, B2> (orientations solved, slice edges home).
//   Phase 2 then searches inside G1 over corner permutation / UD-edge
//   permutation / slice permutation to the solved state.
//
// Improvements over the textbook "first solution" driver:
//   * the first solution is only a starting point: the search keeps going,
//     targeting (best - 1) moves again and again until a fixed node budget
//     is spent;
//   * every cube is attacked from all 48 viewpoints (24 whole-cube
//     rotations x the inverse cube) and the shortest solution wins;
//   * an exact meet-in-the-middle table for phase 1: at start-up a
//     breadth-first search from the solved state marks every
//     (twist, flip, slice) state whose exact phase-1 distance is at
//     most 7 in a bitset. In the phase-1 search, a node with exactly
//     7 moves left to its depth target consults the bitset first:
//     states absent from it are provably too far away, which prunes
//     the barren subtrees the pairwise pruning tables cannot see
//     (their bound saturates at 7 while the true distance is 8+).
//     This replaces the pairwise bound check at that depth, where
//     the exact distance never exceeds the pairwise bound's verdict;
//   * all move and pruning tables are generated deterministically at
//     start-up from the six basic face turns (nothing is shipped as data);
//   * the budget is counted in search nodes only. The program never reads
//     a clock or a random source, so two runs on the same input write the
//     same bytes.
//
// Input / output contract (program/v1): for each instance directory <id>
// in MAKEFUN_INPUT_DIR, read <id>/cube.txt (a 54-letter facelet string in
// Kociemba's order U, R, F, D, L, B) and write <id>/solution.txt under
// MAKEFUN_OUTPUT_DIR with the solving moves in the half-turn metric.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cube model (cubie level)
//
// Corners are numbered URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB (0..7) and
// edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR (0..11), as in the
// task's published cube definition. A cube state is cp/co (corner
// permutation / orientation) and ep/eo (edge permutation / orientation).
// Moves are numbered face * 3 + power with faces in the order U, R, F, D,
// L, B and power 0 = quarter turn clockwise, 1 = half turn, 2 = quarter
// turn counter-clockwise (each counts once, the half-turn metric).

const FACES = 'URFDLB';

interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

function identityCube(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function cloneCube(c: Cubie): Cubie {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

// The six basic quarter turns, as cubie permutations and orientation
// changes (the definition of the physical cube in this facelet order).
const BASIC: Cubie[] = [
  // U
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // R
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // F
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  // D
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // L
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  // B
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// a := a * b (apply b's turn after a), in place. Uses module scratch
// arrays so the operation allocates nothing: it runs inside the
// solver's hottest loop (state reconstruction at phase-1 goal nodes).
const _mcp = new Array<number>(8);
const _mco = new Array<number>(8);
const _mep = new Array<number>(12);
const _meo = new Array<number>(12);
function multiplyInto(a: Cubie, b: Cubie): void {
  for (let i = 0; i < 8; i++) {
    const from = b.cp[i];
    _mcp[i] = a.cp[from];
    _mco[i] = (a.co[from] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const from = b.ep[i];
    _mep[i] = a.ep[from];
    _meo[i] = (a.eo[from] + b.eo[i]) % 2;
  }
  for (let i = 0; i < 8; i++) {
    a.cp[i] = _mcp[i];
    a.co[i] = _mco[i];
  }
  for (let i = 0; i < 12; i++) {
    a.ep[i] = _mep[i];
    a.eo[i] = _meo[i];
  }
}

// MOVES[m] is the cubie transform of move m (face * 3 + power).
const MOVES: Cubie[] = (() => {
  const out: Cubie[] = [];
  for (let face = 0; face < 6; face++) {
    const acc = identityCube();
    for (let power = 0; power < 3; power++) {
      multiplyInto(acc, BASIC[face]);
      out.push(cloneCube(acc));
    }
  }
  return out;
})();

function applyMove(c: Cubie, m: number): void {
  multiplyInto(c, MOVES[m]);
}

function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// The inverse cube state: applying it after c (or c after it) is identity.
function inverseCube(c: Cubie): Cubie {
  const inv = identityCube();
  for (let i = 0; i < 8; i++) {
    inv.cp[c.cp[i]] = i;
    inv.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[c.ep[i]] = i;
    inv.eo[c.ep[i]] = c.eo[i];
  }
  return inv;
}

// ---------------------------------------------------------------------------
// Facelet strings
//
// The facelet positions of each cubie, in the net layout of the task's
// cube definition (face order U, R, F, D, L, B, nine facelets per face).

const CORNER_FACELET: number[][] = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET: number[][] = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function toFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  }
  return out.join('');
}

// Parse a facelet string into cubie form, or null when it names no cube
// a physical cube can be in (bad letters, wrong centres, unknown or
// repeated cubies, or a string the cubie form does not reproduce).
function fromFacelets(s: string): Cubie | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = identityCube();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      const cc = CORNER_COLOR[k];
      if (cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2) { j = k; break; }
    }
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; o = 0; break; }
    }
    if (j < 0) {
      for (let k = 0; k < 12; k++) {
        if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; o = 1; break; }
      }
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

// ---------------------------------------------------------------------------
// Coordinates
//
// Phase 1: twist (3^7 = 2187), flip (2^11 = 2048), slice (C(12,4) = 495,
// the set of positions of the four middle-layer edges FR, FL, BL, BR).
// Phase 2: corner permutation (8! = 40320), UD-edge permutation (8!),
// slice permutation (4! = 24).

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_CORNPERM = 40320;
const N_EDGEPERM = 40320;
const N_SLICEPERM = 24;

function twistCoord(c: Cubie): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + c.co[i];
  return t;
}

function flipCoord(c: Cubie): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + c.eo[i];
  return f;
}

// Binomial coefficients C[n][k] for n <= 12 (0 when k > n or k < 0).
const BINOM: number[][] = (() => {
  const t: number[][] = [];
  for (let n = 0; n <= 12; n++) {
    const row = new Array<number>(13).fill(0);
    row[0] = 1;
    for (let k = 1; k <= n; k++) row[k] = t[n - 1][k - 1] + t[n - 1][k];
    t.push(row);
  }
  return t;
})();

// Slice coordinate: with p0<p1<p2<p3 the positions of the slice edges and
// q_i = 11 - p_{3-i} (so the home positions 8..11 give q = 0,1,2,3), the
// coordinate is C(q0,1)+C(q1,2)+C(q2,3)+C(q3,4); home is 0.
function sliceCoord(c: Cubie): number {
  const p: number[] = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) p.push(i);
  let s = 0;
  for (let i = 0; i < 4; i++) {
    const q = 11 - p[3 - i];
    s += BINOM[q][i + 1];
  }
  return s;
}

// Inverse of sliceCoord: the four slice-edge positions for a coordinate.
function slicePositions(coord: number): number[] {
  const q = [0, 0, 0, 0];
  let rest = coord;
  for (let i = 3; i >= 0; i--) {
    let n = i;
    while (BINOM[n + 1][i + 1] <= rest) n++;
    q[i] = n;
    rest -= BINOM[n][i + 1];
  }
  return [11 - q[3], 11 - q[2], 11 - q[1], 11 - q[0]];
}

// Lehmer-code rank of a permutation of 0..n-1 held in the first n slots.
function permRank(p: number[], n: number): number {
  let rank = 0;
  for (let i = 0; i < n - 1; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    rank = rank * (n - i) + cnt;
  }
  return rank;
}

function permUnrank(rank: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array<number>(n);
  let r = rank;
  for (let i = n - 1; i >= 0; i--) {
    const f = fact(i);
    const idx = Math.floor(r / f);
    r -= idx * f;
    out[n - 1 - i] = avail.splice(idx, 1)[0];
  }
  return out;
}

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function fact(n: number): number {
  return FACT[n];
}

function cornerPermCoord(c: Cubie): number {
  return permRank(c.cp, 8);
}

// Valid when the cube is in G1 (slice edges in positions 8..11).
function edgePermCoord(c: Cubie): number {
  return permRank(c.ep, 8);
}

const _rel = new Array<number>(4);
function slicePermCoord(c: Cubie): number {
  _rel[0] = c.ep[8] - 8;
  _rel[1] = c.ep[9] - 8;
  _rel[2] = c.ep[10] - 8;
  _rel[3] = c.ep[11] - 8;
  return permRank(_rel, 4);
}

// ---------------------------------------------------------------------------
// Tables (all generated deterministically at start-up)
//
// Move tables are built by the representative method: for each coordinate
// value, build one cube having that coordinate (everything else solved),
// apply the move, and read the coordinate back. Pruning tables are plain
// breadth-first searches over pairs of coordinates from the goal state.

// The ten moves of phase 2 (the G1 generators): U, U2, U', D, D2, D',
// R2, L2, F2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

let twistMove: Uint16Array;   // N_TWIST x 18
let flipMove: Uint16Array;    // N_FLIP x 18
let sliceMove: Uint16Array;   // N_SLICE x 18
let cornerMove: Uint16Array;  // N_CORNPERM x 10 (phase-2 moves)
let edgeMove: Uint16Array;    // N_EDGEPERM x 10
let slicePermMove: Uint16Array; // N_SLICEPERM x 10

let twistPrun: Uint8Array;    // N_SLICE x N_TWIST
let flipPrun: Uint8Array;     // N_SLICE x N_FLIP
let orientPrun: Uint8Array;   // N_TWIST x N_FLIP
let cornerPrun: Uint8Array;   // N_SLICEPERM x N_CORNPERM
let edgePrun: Uint8Array;     // N_SLICEPERM x N_EDGEPERM

function buildMoveTables(): void {
  twistMove = new Uint16Array(N_TWIST * 18);
  for (let t = 0; t < N_TWIST; t++) {
    const rep = identityCube();
    let rest = t;
    let sum = 0;
    for (let i = 6; i >= 0; i--) {
      rep.co[i] = rest % 3;
      sum += rep.co[i];
      rest = Math.floor(rest / 3);
    }
    rep.co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const c = cloneCube(rep);
      applyMove(c, m);
      twistMove[t * 18 + m] = twistCoord(c);
    }
  }
  flipMove = new Uint16Array(N_FLIP * 18);
  for (let f = 0; f < N_FLIP; f++) {
    const rep = identityCube();
    let sum = 0;
    for (let i = 0; i < 11; i++) {
      rep.eo[i] = (f >> (10 - i)) & 1;
      sum += rep.eo[i];
    }
    rep.eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const c = cloneCube(rep);
      applyMove(c, m);
      flipMove[f * 18 + m] = flipCoord(c);
    }
  }
  sliceMove = new Uint16Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) {
    const rep = identityCube();
    const pos = slicePositions(s);
    const used = new Array<boolean>(12).fill(false);
    for (let i = 0; i < 4; i++) {
      rep.ep[pos[i]] = 8 + i;
      used[pos[i]] = true;
    }
    let next = 0;
    for (let i = 0; i < 12; i++) {
      if (!used[i]) {
        rep.ep[i] = next;
        next++;
      }
    }
    for (let m = 0; m < 18; m++) {
      const c = cloneCube(rep);
      applyMove(c, m);
      sliceMove[s * 18 + m] = sliceCoord(c);
    }
  }
  cornerMove = new Uint16Array(N_CORNPERM * 10);
  for (let p = 0; p < N_CORNPERM; p++) {
    const rep = identityCube();
    rep.cp = permUnrank(p, 8);
    for (let j = 0; j < 10; j++) {
      const c = cloneCube(rep);
      applyMove(c, P2_MOVES[j]);
      cornerMove[p * 10 + j] = cornerPermCoord(c);
    }
  }
  edgeMove = new Uint16Array(N_EDGEPERM * 10);
  for (let p = 0; p < N_EDGEPERM; p++) {
    const rep = identityCube();
    const perm = permUnrank(p, 8);
    for (let i = 0; i < 8; i++) rep.ep[i] = perm[i];
    for (let j = 0; j < 10; j++) {
      const c = cloneCube(rep);
      applyMove(c, P2_MOVES[j]);
      edgeMove[p * 10 + j] = edgePermCoord(c);
    }
  }
  slicePermMove = new Uint16Array(N_SLICEPERM * 10);
  for (let p = 0; p < N_SLICEPERM; p++) {
    const rep = identityCube();
    const perm = permUnrank(p, 4);
    for (let i = 0; i < 4; i++) rep.ep[8 + i] = 8 + perm[i];
    for (let j = 0; j < 10; j++) {
      const c = cloneCube(rep);
      applyMove(c, P2_MOVES[j]);
      slicePermMove[p * 10 + j] = slicePermCoord(c);
    }
  }
}

// Breadth-first distances from the goal over the product of two
// coordinates: index a * nB + b, where a moves by moveA (a table with
// `moves` columns) and b by moveB. Distances fit in a byte for the
// coordinate pairs used here.
function buildPruning(
  nA: number,
  nB: number,
  moveA: Uint16Array,
  moveB: Uint16Array,
  moves: number[],
): Uint8Array {
  const table = new Uint8Array(nA * nB).fill(255);
  const queue = new Int32Array(nA * nB);
  let head = 0;
  let tail = 0;
  table[0] = 0;
  queue[tail++] = 0;
  const colsA = moves.length === 18 ? 18 : 10;
  while (head < tail) {
    const cur = queue[head++];
    const a = Math.floor(cur / nB);
    const b = cur - a * nB;
    const dist = table[cur] + 1;
    for (let j = 0; j < moves.length; j++) {
      const na = moveA[a * colsA + moves[j]];
      const nb = moveB[b * colsA + moves[j]];
      const nidx = na * nB + nb;
      if (table[nidx] === 255) {
        table[nidx] = dist;
        queue[tail++] = nidx;
      }
    }
  }
  return table;
}

const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const P2_INDEX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; // column indices into the x10 tables

function buildPruningTables(): void {
  // Phase 1: (slice, twist), (slice, flip) and (twist, flip) over all
  // 18 moves. The third table bounds the two orientations jointly,
  // which the two slice tables cannot see.
  twistPrun = buildPruning(N_SLICE, N_TWIST, sliceMove, twistMove, ALL_MOVES);
  flipPrun = buildPruning(N_SLICE, N_FLIP, sliceMove, flipMove, ALL_MOVES);
  orientPrun = buildPruning(N_TWIST, N_FLIP, twistMove, flipMove, ALL_MOVES);
  // Phase 2: (slicePerm, cornerPerm) and (slicePerm, edgePerm); the move
  // tables here are indexed by phase-2 move slot, so pass slot indices.
  cornerPrun = buildPruning(N_SLICEPERM, N_CORNPERM, slicePermMove, cornerMove, P2_INDEX);
  edgePrun = buildPruning(N_SLICEPERM, N_EDGEPERM, slicePermMove, edgeMove, P2_INDEX);
}

function buildTables(): void {
  buildMoveTables();
  buildPruningTables();
  buildMitmTable();
}

// ---------------------------------------------------------------------------
// Exact phase-1 frontier table (meet in the middle)
//
// mitmBits has one bit per (twist, flip, slice) state, packed as
// (twist * N_FLIP + flip) * N_SLICE + slice: the bit is set exactly
// when the state's phase-1 distance (moves needed to reach G1) is at
// most MITM_DEPTH. It is built by breadth-first expansion from the
// solved state over the three phase-1 move tables. The deepest layer
// is only marked, never stored, so the frontier buffers stay small;
// the bitset itself is 2,217,105,920 bits (about 264 MiB).

const MITM_DEPTH = 7;

let mitmBits: Uint8Array;

function buildMitmTable(): void {
  const nStates = N_TWIST * N_FLIP * N_SLICE;
  mitmBits = new Uint8Array(Math.ceil(nStates / 8));
  mitmBits[0] = 1; // the solved state, distance 0
  let frontier = new Int32Array([0]);
  for (let d = 0; d < MITM_DEPTH; d++) {
    const last = d === MITM_DEPTH - 1;
    const next = last ? null : new Int32Array(frontier.length * 18);
    let nCount = 0;
    for (let fi = 0; fi < frontier.length; fi++) {
      const idx = frontier[fi];
      const slice = idx % N_SLICE;
      const restIdx = (idx - slice) / N_SLICE;
      const flip = restIdx % N_FLIP;
      const twist = (restIdx - flip) / N_FLIP;
      const tBase = twist * 18;
      const fBase = flip * 18;
      const sBase = slice * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = (twistMove[tBase + m] * N_FLIP + flipMove[fBase + m]) * N_SLICE + sliceMove[sBase + m];
        const byte = nidx >> 3;
        const bit = 1 << (nidx & 7);
        if ((mitmBits[byte] & bit) === 0) {
          mitmBits[byte] |= bit;
          if (next !== null) next[nCount++] = nidx;
        }
      }
    }
    if (next !== null) frontier = next.subarray(0, nCount);
  }
}

// ---------------------------------------------------------------------------
// Search
//
// Node budget: the only cut-off is a node counter (never a clock), so the
// search is a pure function of the input. `nodeLimit` is an absolute
// value of the counter for the current call; exceeding it throws ABORT.

const ABORT = { aborted: true };

let nodeUsed = 0;
let nodeLimit = 0;

// Total node budget for the whole set, and the per-cube share rule, are
// calibrated so the whole run (table generation included) stays well
// inside the 60 second wall on one CPU; see the self-check notes. Each
// cube may use an equal share of the budget remaining at its turn, so
// nodes a cube does not spend flow to the later cubes.
const SET_NODE_BUDGET = 370_000_000;
const SECURE_NODE_CAP = 4_000_000;
// In the improvement search, a viewpoint's phase-1 prefix is first
// capped at (its phase-1 bound + D1_SLACK): good solutions split close
// to the phase-1 distance, and uncapped prefixes make the phase-1 tree
// explode. If budget remains after every viewpoint is done under the
// cap, a final uncapped pass spends what is left.
const D1_SLACK = 10;
// Improvement works deep on the first DEEP_VIEWS viewpoints and only
// screens the rest (see solveCube).
const DEEP_VIEWS = 14;
const SCREEN_NODES = 200_000;

interface SearchCtx {
  viewCube: Cubie;
  path1: Int32Array;
  path2: Int32Array;
  found1: number; // length of the phase-1 prefix of the found solution
  found2: number; // length of the phase-2 suffix of the found solution
}

// Phase 2 IDA* driver: iterative deepening from the pruning bound up to
// maxLen. On success ctx.found2 holds the solution length.
function runPhase2(ctx: SearchCtx, cp: number, ep: number, sp: number, maxLen: number): boolean {
  const h = Math.max(cornerPrun[sp * N_CORNPERM + cp], edgePrun[sp * N_EDGEPERM + ep]);
  for (let limit = h; limit <= maxLen; limit++) {
    if (dfs2(ctx, cp, ep, sp, 0, limit, -1)) return true;
  }
  return false;
}

function dfs2(ctx: SearchCtx, cp: number, ep: number, sp: number, g: number, limit: number, prevFace: number): boolean {
  if (++nodeUsed > nodeLimit) throw ABORT;
  if (cp === 0 && ep === 0 && sp === 0) {
    ctx.found2 = g;
    return true;
  }
  // Lazy bound: the second table is read only when the first one does
  // not already prune (the max needs both, but a prune needs only one).
  const rest = limit - g;
  const hC = cornerPrun[sp * N_CORNPERM + cp];
  if (hC > rest) return false;
  if (edgePrun[sp * N_EDGEPERM + ep] > rest) return false;
  const prevAxis = prevFace < 0 ? -1 : prevFace % 3;
  for (let j = 0; j < 10; j++) {
    const m = P2_MOVES[j];
    const face = (m / 3) | 0;
    if (prevFace >= 0 && face % 3 === prevAxis && face <= prevFace) continue;
    ctx.path2[g] = m;
    if (dfs2(ctx, cornerMove[cp * 10 + j], edgeMove[ep * 10 + j], slicePermMove[sp * 10 + j], g + 1, limit, face)) {
      return true;
    }
  }
  return false;
}

// Called at a phase-1 goal node (the path in ctx.path1, of length ctx.d1,
// brings the view cube into G1). Rebuilds the cubie state in a scratch
// cube, reads the phase-2 coordinates and tries to complete within the
// moves still allowed: in stopAtFirst mode, up to the fixed target; in
// improve mode, strictly below the best length found so far (which this
// call tightens on success). Each attempt is charged a fixed node fee:
// the state reconstruction costs roughly as much as a few dozen search
// nodes, and charging for it keeps the budget an honest proxy for
// running time.
const ATTEMPT_NODE_COST = 32;
const _replay: Cubie = identityCube();

function tryPhase2(ctx: Ctx): boolean {
  nodeUsed += ATTEMPT_NODE_COST;
  if (nodeUsed > nodeLimit) throw ABORT;
  const limit = (ctx.stopAtFirst ? ctx.target : ctx.bestLen - 1) - ctx.d1;
  if (limit < 0) return false;
  const src = ctx.viewCube;
  for (let i = 0; i < 8; i++) {
    _replay.cp[i] = src.cp[i];
    _replay.co[i] = src.co[i];
  }
  for (let i = 0; i < 12; i++) {
    _replay.ep[i] = src.ep[i];
    _replay.eo[i] = src.eo[i];
  }
  for (let i = 0; i < ctx.d1; i++) applyMove(_replay, ctx.path1[i]);
  const cp = cornerPermCoord(_replay);
  const ep = edgePermCoord(_replay);
  const sp = slicePermCoord(_replay);
  const h = Math.max(cornerPrun[sp * N_CORNPERM + cp], edgePrun[sp * N_EDGEPERM + ep]);
  if (h > limit) return false;
  if (!runPhase2(ctx, cp, ep, sp, limit)) return false;
  const total = ctx.d1 + ctx.found2;
  const moves: number[] = [];
  for (let i = 0; i < ctx.d1; i++) moves.push(ctx.path1[i]);
  for (let i = 0; i < ctx.found2; i++) moves.push(ctx.path2[i]);
  ctx.bestMoves = moves;
  ctx.bestLen = total;
  ctx.bestSplit = ctx.d1;
  return true;
}

interface Ctx extends SearchCtx {
  d1: number;
  target: number; // stopAtFirst mode: the fixed total-length target
  bestLen: number; // improve mode: length of the best solution so far
  bestMoves: number[] | null;
  bestSplit: number;
  stopAtFirst: boolean;
}

// Exact-depth phase-1 DFS (used by solveFirst): the bound is checked
// at entry (a few table reads per node); checking every child in the
// parent instead was measured ~14x slower, because each child check
// reads the large pruning tables at random offsets. A node that
// reaches the phase-1 goal early is pruned: that state is handled by
// the iteration with the smaller d1 (splitting any solution at its
// last entry into G1 shows no solution is lost).
function dfs1(ctx: Ctx, twist: number, flip: number, slice: number, g: number, prevFace: number): boolean {
  if (++nodeUsed > nodeLimit) throw ABORT;
  const rest = ctx.d1 - g;
  if (rest === MITM_DEPTH) {
    // Exact frontier check: the pairwise bounds saturate here (they
    // report 7 for many states whose true phase-1 distance is 8 or
    // more), so consult the exact table instead. A state in the table
    // has exact distance at most rest, which implies every pairwise
    // bound passes too, so the table check replaces them at this
    // depth; a state absent from the table is pruned outright.
    const idx = (twist * N_FLIP + flip) * N_SLICE + slice;
    if ((mitmBits[idx >> 3] & (1 << (idx & 7))) === 0) return false;
  } else {
    // Lazy bound: read the two slice tables first; the large (twist,
    // flip) table is touched only when they do not already prune.
    const hT = twistPrun[slice * N_TWIST + twist];
    if (hT > rest) return false;
    const hF = flipPrun[slice * N_FLIP + flip];
    if (hF > rest) return false;
    if (orientPrun[twist * N_FLIP + flip] > rest) return false;
  }
  if (twist === 0 && flip === 0 && slice === 0) {
    if (g < ctx.d1) return false;
    const found = tryPhase2(ctx);
    return found && ctx.stopAtFirst;
  }
  const prevAxis = prevFace < 0 ? -1 : prevFace % 3;
  for (let face = 0; face < 6; face++) {
    if (prevFace >= 0 && face % 3 === prevAxis && face <= prevFace) continue;
    for (let power = 0; power < 3; power++) {
      const m = face * 3 + power;
      ctx.path1[g] = m;
      if (dfs1(ctx, twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], g + 1, face)) {
        return true;
      }
    }
  }
  return false;
}

interface SolveResult {
  moves: number[] | null; // in the view's frame
  split1: number;         // phase-1 length of the found solution
  aborted: boolean;
}

function newCtx(viewCube: Cubie, stopAtFirst: boolean): Ctx {
  return {
    viewCube,
    path1: new Int32Array(40),
    path2: new Int32Array(40),
    found1: 0,
    found2: 0,
    d1: 0,
    target: 0,
    bestLen: 0,
    bestMoves: null,
    bestSplit: 0,
    stopAtFirst,
  };
}

function phase1Heuristic(viewCube: Cubie): { twist: number; flip: number; slice: number; h1: number } {
  const twist = twistCoord(viewCube);
  const flip = flipCoord(viewCube);
  const slice = sliceCoord(viewCube);
  const h1 = Math.max(
    twistPrun[slice * N_TWIST + twist],
    flipPrun[slice * N_FLIP + flip],
    orientPrun[twist * N_FLIP + flip],
  );
  return { twist, flip, slice, h1 };
}

// Find a first solution of the view cube with at most `target` moves
// (used to secure a cube). Stops at the first solution found.
function solveFirst(viewCube: Cubie, target: number, endLimit: number): SolveResult {
  const ctx = newCtx(viewCube, true);
  ctx.target = target;
  const { twist, flip, slice, h1 } = phase1Heuristic(viewCube);
  nodeLimit = endLimit;
  try {
    for (let d1 = h1; d1 <= target; d1++) {
      ctx.d1 = d1;
      let found = false;
      if (d1 === 0) {
        found = twist === 0 && flip === 0 && slice === 0 && tryPhase2(ctx);
      } else {
        found = dfs1(ctx, twist, flip, slice, 0, -1);
      }
      if (found && ctx.bestMoves !== null) {
        return { moves: ctx.bestMoves, split1: ctx.bestSplit, aborted: false };
      }
    }
  } catch (e) {
    if (e === ABORT) return { moves: ctx.bestMoves, split1: ctx.bestSplit, aborted: true };
    throw e;
  }
  return { moves: null, split1: 0, aborted: false };
}

// Anytime improvement: search the view cube for solutions strictly
// shorter than `bound` (bestLen starts at bound), tightening the bound
// on every find, until the phase-1 depths are exhausted or the node
// counter reaches endLimit. Phase-1 depths are tried in order of
// increasing distance from `hint` (the split that last worked for this
// viewpoint, or a small default offset): productive splits cluster
// there, and finds matter more than proofs. A null result with
// aborted=false means the (capped) search was exhaustive.
function improveUpTo(viewCube: Cubie, bound: number, endLimit: number, d1Cap: number, hint: number): SolveResult {
  const ctx = newCtx(viewCube, false);
  ctx.bestLen = bound;
  const { twist, flip, slice, h1 } = phase1Heuristic(viewCube);
  nodeLimit = endLimit;
  const cap = Math.min(d1Cap, bound - 1);
  const order: number[] = [];
  const h = Math.max(h1, Math.min(hint, cap));
  for (let d = h; d <= cap; d++) order.push(d);
  for (let d = h - 1; d >= h1; d--) order.push(d);
  try {
    for (const d1 of order) {
      if (d1 >= ctx.bestLen) continue;
      ctx.d1 = d1;
      if (d1 === 0) {
        if (twist === 0 && flip === 0 && slice === 0) tryPhase2(ctx);
      } else {
        dfs1(ctx, twist, flip, slice, 0, -1);
      }
      if (ctx.bestLen <= h1) break;
    }
  } catch (e) {
    if (e === ABORT) return { moves: ctx.bestMoves, split1: ctx.bestSplit, aborted: true };
    throw e;
  }
  return { moves: ctx.bestMoves, split1: ctx.bestSplit, aborted: false };
}

// ---------------------------------------------------------------------------
// Viewpoints: 24 whole-cube rotations x {cube, inverse cube}
//
// A rotation is a 3x3 signed permutation matrix with determinant +1. It
// acts on facelets through the 3D position / normal of each facelet.
// Solving the rotated cube and mapping each solution move's face back
// through the inverse rotation gives a solution of the original cube;
// solving the inverse cube and reversing the solution with each move
// inverted does the same.

// [x, y, z] of facelet (r, c) of each face, and its outward normal.
function faceletFrame(face: number, r: number, c: number): { pos: number[]; nor: number[] } {
  switch (face) {
    case 0: return { pos: [c - 1, 1, r - 1], nor: [0, 1, 0] };        // U
    case 1: return { pos: [1, 1 - r, 1 - c], nor: [1, 0, 0] };        // R
    case 2: return { pos: [c - 1, 1 - r, 1], nor: [0, 0, 1] };        // F
    case 3: return { pos: [c - 1, -1, 1 - r], nor: [0, -1, 0] };      // D
    case 4: return { pos: [-1, 1 - r, c - 1], nor: [-1, 0, 0] };      // L
    default: return { pos: [1 - c, 1 - r, -1], nor: [0, 0, -1] };     // B
  }
}

const FACE_NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];

function vecKey(v: number[]): string {
  return v[0] + ',' + v[1] + ',' + v[2];
}

interface Rotation {
  sigma: Int32Array;      // rotated string: out[sigma[j]] = tau(in[j])
  tau: number[];          // letter permutation: face -> face its colour moves to
  faceBack: number[];     // face in the rotated frame -> original face (tau^-1)
}

const ROTATIONS: Rotation[] = (() => {
  // Index of each facelet by its (position, normal) pair.
  const byFrame = new Map<string, number>();
  const frames: { pos: number[]; nor: number[] }[] = [];
  for (let face = 0; face < 6; face++) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const fr = faceletFrame(face, r, c);
        frames.push(fr);
        byFrame.set(vecKey(fr.pos) + '|' + vecKey(fr.nor), face * 9 + r * 3 + c);
      }
    }
  }
  const faceOfNormal = new Map<string, number>();
  for (let f = 0; f < 6; f++) faceOfNormal.set(vecKey(FACE_NORMALS[f]), f);

  const perms: number[][] = [
    [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
  ];
  const out: Rotation[] = [];
  for (const perm of perms) {
    // Parity of the permutation (determinant sign).
    let inv = 0;
    for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) if (perm[j] < perm[i]) inv++;
    const permSign = inv % 2 === 0 ? 1 : -1;
    for (let s = 0; s < 8; s++) {
      const signs = [0, 1, 2].map((i) => (((s >> i) & 1) === 1 ? -1 : 1));
      if (permSign * signs[0] * signs[1] * signs[2] !== 1) continue;
      // M[i][perm[i]] = signs[i]; apply M to column vectors.
      const apply = (v: number[]): number[] => {
        const w = [0, 0, 0];
        for (let i = 0; i < 3; i++) w[i] = signs[i] * v[perm[i]];
        return w;
      };
      const sigma = new Int32Array(54);
      for (let j = 0; j < 54; j++) {
        const p = apply(frames[j].pos);
        const n = apply(frames[j].nor);
        sigma[j] = byFrame.get(vecKey(p) + '|' + vecKey(n)) as number;
      }
      // The letter permutation tau: the colour of face f moves to the
      // face whose normal is M * n_f. Permuting the letters as well as
      // the positions is what makes the rotated string a cube state in
      // the standard frame again (centres back in place): the viewpoint
      // is the conjugation of the state by the rotation.
      const tau = new Array<number>(6);
      for (let f = 0; f < 6; f++) {
        tau[f] = faceOfNormal.get(vecKey(apply(FACE_NORMALS[f]))) as number;
      }
      // Inverse rotation is the transpose: (M^-1 v)[perm[i]] = signs[i] * v[i].
      const faceBack = new Array<number>(6);
      for (let f = 0; f < 6; f++) {
        const n = FACE_NORMALS[f];
        const w = [0, 0, 0];
        for (let i = 0; i < 3; i++) w[perm[i]] = signs[i] * n[i];
        faceBack[f] = faceOfNormal.get(vecKey(w)) as number;
      }
      out.push({ sigma, tau, faceBack });
    }
  }
  return out;
})();

function rotateString(s: string, rot: Rotation): string {
  const out = new Array<string>(54);
  for (let j = 0; j < 54; j++) {
    out[rot.sigma[j]] = FACES[rot.tau[FACES.indexOf(s[j])]];
  }
  return out.join('');
}

// Merge adjacent turns of the same face (the concatenation of a phase-1
// prefix and a phase-2 suffix can share a face at the seam).
function mergeMoves(moves: number[]): number[] {
  const stack: number[] = [];
  for (const m of moves) {
    const face = (m / 3) | 0;
    const q = (m % 3) + 1;
    if (stack.length > 0 && ((stack[stack.length - 1] / 3) | 0) === face) {
      const prev = stack.pop() as number;
      const sum = ((prev % 3) + 1 + q) % 4;
      if (sum !== 0) stack.push(face * 3 + (sum - 1));
    } else {
      stack.push(m);
    }
  }
  return stack;
}

const INV_POWER = [2, 1, 0];

// Map a solution found in a viewpoint back to the original cube's frame.
function mapBack(moves: number[], rot: Rotation, inv: boolean): number[] {
  let out = moves;
  if (rot !== ROTATIONS[0]) {
    out = out.map((m) => {
      const face = rot.faceBack[(m / 3) | 0];
      return face * 3 + (m % 3);
    });
  }
  if (inv) {
    const rev: number[] = [];
    for (let i = out.length - 1; i >= 0; i--) {
      const m = out[i];
      rev.push(((m / 3) | 0) * 3 + INV_POWER[m % 3]);
    }
    out = rev;
  }
  return out;
}

interface View {
  cube: Cubie;
  rot: Rotation;
  inv: boolean;
  h1: number;
}

function phase1Bound(c: Cubie): number {
  const twist = twistCoord(c);
  const flip = flipCoord(c);
  const slice = sliceCoord(c);
  return Math.max(
    twistPrun[slice * N_TWIST + twist],
    flipPrun[slice * N_FLIP + flip],
    orientPrun[twist * N_FLIP + flip],
  );
}

interface CubeWork {
  views: View[];
  best: number[];
  bestSplit: number[];
  floor: number;
  deep: boolean[];
  exhaustedBelow: number[];
}

// Build the viewpoints of one cube and secure a first solution from
// the plain viewpoint. Returns null when even the securing search
// failed (should not happen for a real cube: a two-phase solution
// always exists well inside the caps).
function prepareWork(base: Cubie, secureEnd: number): CubeWork | null {
  if (isSolved(base)) return { views: [], best: [], bestSplit: [], floor: 0, deep: [], exhaustedBelow: [] };
  const views: View[] = [];
  for (let r = 0; r < ROTATIONS.length; r++) {
    for (const inv of [false, true]) {
      const src = inv ? inverseCube(base) : base;
      const str = r === 0 ? toFacelets(src) : rotateString(toFacelets(src), ROTATIONS[r]);
      const cube = fromFacelets(str);
      if (cube === null) continue;
      views.push({ cube, rot: ROTATIONS[r], inv, h1: phase1Bound(cube) });
    }
  }
  // View order: identity first, its inverse second, then the rest by
  // ascending phase-1 bound (shallower viewpoints search cheaper and
  // leave more room for phase 2). The sort is stable, so equal keys
  // keep the deterministic generation order.
  views.sort((a, b) => {
    const ka = a.rot === ROTATIONS[0] ? (a.inv ? 1 : 0) : a.inv ? 3 : 2;
    const kb = b.rot === ROTATIONS[0] ? (b.inv ? 1 : 0) : b.inv ? 3 : 2;
    if (ka !== kb) return ka - kb;
    return a.h1 - b.h1;
  });
  let floor = 0;
  for (const v of views) if (v.h1 > floor) floor = v.h1;

  // Secure a first solution from the plain viewpoint.
  const bestSplit = new Array<number>(views.length).fill(0);
  const firstEnd = Math.min(nodeUsed + SECURE_NODE_CAP, secureEnd);
  let r = solveFirst(views[0].cube, 24, firstEnd);
  if (r.moves === null) {
    r = solveFirst(views[0].cube, 30, secureEnd);
  }
  if (r.moves === null) return null;
  const best = mergeMoves(mapBack(r.moves, views[0].rot, views[0].inv));
  bestSplit[0] = r.split1;
  return {
    views,
    best,
    bestSplit,
    floor,
    deep: views.map((_, vi) => vi < DEEP_VIEWS),
    exhaustedBelow: new Array<number>(views.length).fill(0),
  };
}

// Improvement. Two tiers of viewpoints:
  //   * a deep set (the first DEEP_VIEWS viewpoints in the order
  //     above) that receives large, repeated slices in weight order --
  //     depth on a few viewpoints finds more than thin slices on all;
  //   * every other viewpoint gets one small screening attempt per
  //     phase; a viewpoint that improves the incumbent is promoted
  //     into the deep set.
  // Rounds within a tier telescope: a viewpoint's slice is its
  // weight's share of the nodes this cube has left in the phase, so
  // unspent nodes flow to the others, and a viewpoint proven unable to
  // beat the incumbent drops out. The first phase caps each
  // viewpoint's phase-1 prefix (see D1_SLACK) and may spend at most
  // 70% of the cube's allowance; the rest is reserved for a final
  // uncapped phase, whose wider prefixes some cubes need.
function improveWork(w: CubeWork, allowanceEnd: number, mode: 'full' | 'uncappedOnly'): void {
  const views = w.views;
  const bestSplit = w.bestSplit;
  const floor = w.floor;
  let best = w.best;
  const weight = views.map((v) => (v.rot === ROTATIONS[0] ? (v.inv ? 4 : 8) : 1));
  const deep = w.deep;
  const cubeStart = nodeUsed;
  const phases: boolean[] = mode === 'full' ? [true, false] : [false];
  for (const capped of phases) {
    const phaseEnd = mode === 'full' && capped
      ? cubeStart + Math.floor((allowanceEnd - cubeStart) * 0.7)
      : allowanceEnd;
    if (mode === 'full' && capped) {
      // Screening pass over the non-deep viewpoints.
      for (let vi = 0; vi < views.length && nodeUsed < phaseEnd && best.length > floor; vi++) {
        if (deep[vi] || views[vi].h1 >= best.length) continue;
        const cap = Math.max(views[vi].h1 + D1_SLACK, bestSplit[vi]);
        const res = improveUpTo(views[vi].cube, best.length, Math.min(nodeUsed + SCREEN_NODES, phaseEnd), cap, views[vi].h1 + 3);
        if (res.moves !== null) {
          const cand = mergeMoves(mapBack(res.moves, views[vi].rot, views[vi].inv));
          if (cand.length < best.length) {
            best = cand;
            bestSplit[vi] = res.split1;
            deep[vi] = true; // promoted
          }
        }
      }
    }
    const exhausted = new Array<boolean>(views.length).fill(false);
    while (nodeUsed < phaseEnd && best.length > floor) {
      const active: number[] = [];
      for (let vi = 0; vi < views.length; vi++) {
        if (!deep[vi] || exhausted[vi] || views[vi].h1 >= best.length) continue;
        // A viewpoint exhaustively searched (uncapped) for a solution
        // shorter than exhaustedBelow[vi] has none; the incumbent only
        // shrinks, so it never needs an uncapped search again.
        if (!capped && w.exhaustedBelow[vi] > 0 && best.length <= w.exhaustedBelow[vi]) continue;
        active.push(vi);
      }
      if (active.length === 0) break;
      for (let ai = 0; ai < active.length; ai++) {
        if (nodeUsed >= phaseEnd || best.length <= floor) break;
        const vi = active[ai];
        const view = views[vi];
        let wSum = 0;
        for (let k = ai; k < active.length; k++) wSum += weight[active[k]];
        const sliceEnd = nodeUsed + Math.max(1, Math.floor(((phaseEnd - nodeUsed) * weight[vi]) / wSum));
        while (nodeUsed < sliceEnd && best.length > floor) {
          const cap = capped ? Math.max(view.h1 + D1_SLACK, bestSplit[vi]) : best.length - 1;
          const hint = bestSplit[vi] > 0 ? bestSplit[vi] : view.h1 + 3;
          const boundAtCall = best.length;
          const res = improveUpTo(view.cube, best.length, sliceEnd, cap, hint);
          if (res.moves !== null) {
            const cand = mergeMoves(mapBack(res.moves, view.rot, view.inv));
            if (cand.length < best.length) {
              best = cand;
              bestSplit[vi] = res.split1;
            }
          } else if (!res.aborted) {
            exhausted[vi] = true; // cannot beat best (under this cap)
            if (!capped) w.exhaustedBelow[vi] = boundAtCall;
            break;
          } else {
            break; // slice spent
          }
        }
      }
    }
  }
  w.best = best;
}

// ---------------------------------------------------------------------------
// Driver

const MOVE_SUFFIX = ['', '2', "'"];

function moveName(m: number): string {
  return FACES[(m / 3) | 0] + MOVE_SUFFIX[m % 3];
}

// Solve one cube end to end: secure a first solution, then improve
// it until the cube's allowance (an equal share of the budget that
// remains at its turn) is spent.
function solveCube(base: Cubie, allowanceEnd: number): number[] | null {
  const w = prepareWork(base, allowanceEnd);
  if (w === null) return null;
  if (w.best.length > w.floor && allowanceEnd > nodeUsed) {
    improveWork(w, allowanceEnd, 'full');
  }
  return w.best;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids: string[];
  try {
    ids = readdirSync(inputDir).sort();
  } catch {
    return;
  }
  buildTables();
  const n = ids.length;
  for (let idx = 0; idx < n; idx++) {
    const id = ids[idx];
    // This cube may spend an equal share of the budget that remains;
    // what it does not spend flows to the later cubes.
    const allowanceEnd = nodeUsed + Math.floor((SET_NODE_BUDGET - nodeUsed) / (n - idx));
    let text = 'U\n'; // format-valid fallback (answered, worth 0)
    try {
      const raw = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8');
      const cube = fromFacelets(raw.trim());
      if (cube !== null) {
        const sol = solveCube(cube, allowanceEnd);
        if (sol !== null) text = sol.map(moveName).join(' ') + '\n';
      }
    } catch {
      // Per-instance isolation: one bad instance must not sink the run.
    }
    try {
      mkdirSync(join(outputDir, id), { recursive: true });
      writeFileSync(join(outputDir, id, 'solution.txt'), text);
    } catch {
      // Nothing more can be done for this instance.
    }
  }
}

main();
