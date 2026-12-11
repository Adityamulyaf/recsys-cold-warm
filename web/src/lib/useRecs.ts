import { useMemo } from 'react'
import { useData, type UserCurve } from './data'
import { because, popularTop, scoreHistory, topK, type Knn } from './recommender'

const NONE: readonly number[] = []

export interface Rec { i: number; reason?: string }
export interface Recs {
  n: number
  /** n >= threshold hasil eksperimen (N = 4) */
  warm: boolean
  /** HR@10 di N ini dibanding HR@10 saat kurva sudah datar (0..1); null kalau belum ada riwayat */
  maturity: number | null
  /** rekomendasi ItemKNN dari seluruh riwayat (kosong kalau belum ada riwayat) */
  forYou: Rec[]
  /** fallback populer: sama untuk semua user, tanpa film yang sudah ditonton */
  popular: Rec[]
  /** film yang paling mirip dengan film terakhir yang ditonton */
  moreLike: Rec[]
  /** perubahan Untukmu setiap kali satu film ditambahkan (langkah 1 -> 2 dan seterusnya) */
  changes: Change[]
}

export interface Change {
  /** jumlah film di riwayat setelah langkah ini */
  n: number
  /** film yang baru masuk Top-K dibanding langkah sebelumnya */
  entered: number[]
  /** film yang keluar dari Top-K (tidak termasuk film yang baru saja ditonton) */
  left: number[]
}

/** Top-K untuk setiap awalan riwayat, lalu bandingkan dengan awalan sebelumnya.
 *  Definisinya sama dengan churn di scripts/export_demo_data.py: |Top-K(n) \ Top-K(n-1)|. */
export function changeLog(knn: Knn, history: readonly number[], K: number, hidden: ReadonlySet<number> = new Set()): Change[] {
  const out: Change[] = []
  let prev: number[] | null = null
  for (let n = 1; n <= history.length; n++) {
    const prefix = history.slice(0, n)
    const cur = topK(scoreHistory(knn, prefix), new Set([...prefix, ...hidden]), K)
    if (prev) {
      const now = new Set(cur), before = new Set(prev)
      out.push({
        n,
        entered: cur.filter((i) => !before.has(i)),
        left: prev.filter((i) => !now.has(i) && i !== history[n - 1]),
      })
    }
    prev = cur
  }
  return out
}

/** Kematangan rekomendasi untuk N film, dari kurva User-Based ML-1M.
 *  Acuan "datar" = rata-rata HR@10 untuk N >= 16. Kurvanya sedikit naik-turun karena noise,
 *  jadi dipakai nilai tertinggi sampai N ini supaya kematangan tidak turun saat film bertambah. */
export function maturityAt(c: UserCurve, n: number): number | null {
  if (n < 1) return null
  const flat = c.Ns.map((N, k) => (N >= 16 ? c.knn.HR[k] : NaN)).filter((x) => !Number.isNaN(x))
  const plateau = flat.reduce((a, b) => a + b, 0) / flat.length
  let best = 0
  c.Ns.forEach((N, k) => { if (N <= n) best = Math.max(best, c.knn.HR[k]) })
  return Math.min(best / plateau, 1)
}

/** `alsoExclude`: film yang tidak boleh direkomendasikan walau tidak ada di riwayat yang terlihat
 *  (dipakai "Coba user asli": seluruh riwayat user dikeluarkan dari kandidat, seperti di eksperimen). */
export function useRecs(history: number[], K = 12, alsoExclude: readonly number[] = NONE): Recs {
  const { knn, popOrder, meta, movies, userCurve, newFilms } = useData()
  return useMemo(() => {
    // film di baris "Baru ditambahkan" dianggap belum dikenal model, jadi tidak ikut direkomendasikan
    const hidden = new Set([...newFilms.map((f) => f.i), ...alsoExclude])
    const seen = new Set([...history, ...hidden])
    const forYou = history.length === 0 ? [] : topK(scoreHistory(knn, history), seen, K).map((i) => {
      const b = because(knn, history, i, 1)
      return { i, reason: b.length ? `Mirip ${movies.title[b[0].item]}` : undefined }
    })
    const popular = popularTop(popOrder, seen, K).map((i) => ({ i, reason: `#${movies.popRank[i]} paling banyak ditonton` }))
    const last = history.at(-1)
    const moreLike = last === undefined ? [] : topK(scoreHistory(knn, [last]), seen, K).map((i) => ({ i }))
    return {
      n: history.length,
      warm: history.length >= meta.thresholdUser,
      maturity: maturityAt(userCurve, history.length),
      forYou, popular, moreLike,
      changes: changeLog(knn, history, K, hidden),
    }
  }, [history, K, alsoExclude, knn, popOrder, meta, movies, userCurve, newFilms])
}
