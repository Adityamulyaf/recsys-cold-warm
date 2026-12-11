import type { ReplayUser } from './data'
import { rankOf, scoreHistory, type Knn } from './recommender'

/** N film pertama yang ditambahkan, diurutkan kembali sesuai urutan waktu aslinya
 *  (sama seperti user_based_curve: N film acak, urutan waktu dipertahankan). */
export function chronoPrefix(user: ReplayUser, N: number): number[] {
  const pos = new Map(user.hist.map((i, k) => [i, k]))
  return user.steps.slice(0, N).sort((a, b) => pos.get(a)! - pos.get(b)!)
}

/** Peringkat film berikutnya (gt) untuk N = 1..upTo. Kandidat tanpa seluruh riwayat user. */
export function replayRanks(knn: Knn, user: ReplayUser, upTo: number): number[] {
  const exclude = new Set(user.hist)
  const out: number[] = []
  for (let N = 1; N <= upTo; N++) out.push(rankOf(scoreHistory(knn, chronoPrefix(user, N)), exclude, user.gt))
  return out
}
