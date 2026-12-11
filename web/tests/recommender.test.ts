import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { parseKnn, popularRank, popularTop, popularityOrder, rankOf, scoreHistory, sim, topK } from '../src/lib/recommender'

const root = new URL('..', import.meta.url)
const buf = readFileSync(new URL('public/data/knn.bin', root))
const knn = parseKnn(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
const parity: { history: number[]; top10: number[]; scores: number[] }[] = JSON.parse(
  readFileSync(new URL('tests/fixtures/parity.json', root), 'utf8'),
)

describe('ItemKNN di browser == Python (scripts/export_demo_data.py)', () => {
  it('memuat matriks 3706 film', () => {
    expect(knn.n).toBe(3706)
  })

  it(`Top-10 identik untuk ${parity.length} riwayat acak user test`, () => {
    let same = 0
    for (const p of parity) {
      const scores = scoreHistory(knn, p.history)
      const got = topK(scores, new Set(p.history), 10)
      if (JSON.stringify(got) === JSON.stringify(p.top10)) same++
      else expect(got).toEqual(p.top10)
      got.forEach((j, r) => expect(scores[j]).toBe(p.scores[r]))
    }
    expect(same).toBe(parity.length)
  })

  it('rankOf konsisten dengan topK', () => {
    const p = parity[0]
    const scores = scoreHistory(knn, p.history)
    const ex = new Set(p.history)
    p.top10.forEach((j, r) => expect(rankOf(scores, ex, j)).toBe(r + 1))
  })

  it('sim() membaca nilai yang sama dengan penjumlahan skor', () => {
    const p = parity[1]
    const j = p.top10[0]
    const total = p.history.reduce((s, h) => s + sim(knn, h, j), 0)
    expect(total).toBeCloseTo(p.scores[0], 6)
  })
})

describe('fallback populer', () => {
  const pop = [5, 9, 9, 1, 7]
  const order = popularityOrder(pop)
  it('urut interaksi terbanyak, seri ke indeks kecil', () => {
    expect(order).toEqual([1, 2, 4, 0, 3])
  })
  it('melewati film yang sudah ditonton', () => {
    expect(popularTop(order, new Set([2]), 3)).toEqual([1, 4, 0])
    expect(popularRank(order, new Set([2]), 0)).toBe(3)
  })
})
