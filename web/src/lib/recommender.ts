// Rekomendasi ItemKNN di browser. Mereproduksi ItemKNN.score di src/coldwarm.py:
// skor kandidat j = jumlah S[h, j] untuk setiap film h di riwayat.
// knn.bin menyimpan baris S per film (format CSR) yang diekspor scripts/export_demo_data.py.

export interface Knn {
  n: number
  indptr: Uint32Array
  vals: Float32Array
  cols: Uint16Array
}

export function parseKnn(buf: ArrayBuffer): Knn {
  const view = new DataView(buf)
  const magic = String.fromCharCode(...new Uint8Array(buf, 0, 4))
  if (magic !== 'KNN1') throw new Error('knn.bin tidak valid')
  const n = view.getUint32(4, true)
  const nnz = view.getUint32(8, true)
  let off = 12
  const indptr = new Uint32Array(buf, off, n + 1)
  off += 4 * (n + 1)
  const vals = new Float32Array(buf, off, nnz)
  off += 4 * nnz
  const cols = new Uint16Array(buf, off, nnz)
  return { n, indptr, vals, cols }
}

/** Skor semua film untuk sebuah riwayat. Dijumlah dalam float64 dengan urutan riwayat,
 *  sama seperti pengecekan parity di skrip ekspor. */
export function scoreHistory(knn: Knn, history: readonly number[]): Float64Array {
  const acc = new Float64Array(knn.n)
  for (const h of history) {
    const a = knn.indptr[h]
    const b = knn.indptr[h + 1]
    for (let p = a; p < b; p++) acc[knn.cols[p]] += knn.vals[p]
  }
  return acc
}

/** Top-K dengan skor tertinggi; seri dipecah berdasar indeks terkecil (seperti argsort stable). */
export function topK(scores: Float64Array, exclude: ReadonlySet<number>, K: number): number[] {
  const best: number[] = []
  for (let j = 0; j < scores.length; j++) {
    if (exclude.has(j)) continue
    const s = scores[j]
    if (best.length === K && s <= scores[best[K - 1]]) continue
    let pos = best.length
    while (pos > 0 && scores[best[pos - 1]] < s) pos--
    best.splice(pos, 0, j)
    if (best.length > K) best.pop()
  }
  return best
}

/** Posisi (1-based) film target di antara semua kandidat. */
export function rankOf(scores: Float64Array, exclude: ReadonlySet<number>, target: number): number {
  const st = scores[target]
  let rank = 1
  for (let j = 0; j < scores.length; j++) {
    if (j === target || exclude.has(j)) continue
    if (scores[j] > st || (scores[j] === st && j < target)) rank++
  }
  return rank
}

/** S[h, j] — kolom dalam satu baris tersimpan urut naik, jadi cukup binary search. */
export function sim(knn: Knn, h: number, j: number): number {
  let lo = knn.indptr[h]
  let hi = knn.indptr[h + 1] - 1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    const c = knn.cols[mid]
    if (c === j) return knn.vals[mid]
    if (c < j) lo = mid + 1
    else hi = mid - 1
  }
  return 0
}

/** Film di riwayat yang paling menyumbang skor kandidat j. */
export function because(knn: Knn, history: readonly number[], j: number, max = 2): { item: number; sim: number }[] {
  return history
    .map((h) => ({ item: h, sim: sim(knn, h, j) }))
    .filter((x) => x.sim > 0)
    .sort((a, b) => b.sim - a.sim)
    .slice(0, max)
}

/** Fallback populer: film dengan interaksi terbanyak yang belum ditonton. */
export function popularTop(popOrder: readonly number[], exclude: ReadonlySet<number>, K: number): number[] {
  const out: number[] = []
  for (const i of popOrder) {
    if (exclude.has(i)) continue
    out.push(i)
    if (out.length === K) break
  }
  return out
}

export function popularRank(popOrder: readonly number[], exclude: ReadonlySet<number>, target: number): number {
  let rank = 1
  for (const i of popOrder) {
    if (i === target) return rank
    if (!exclude.has(i)) rank++
  }
  return rank
}

/** Urutan popularitas: interaksi terbanyak dulu, seri dipecah indeks (argsort stable). */
export function popularityOrder(pop: readonly number[]): number[] {
  return pop.map((_, i) => i).sort((a, b) => pop[b] - pop[a] || a - b)
}
