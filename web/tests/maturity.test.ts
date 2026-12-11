import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import type { UserCurve } from '../src/lib/data'
import { maturityAt } from '../src/lib/useRecs'

const curve: UserCurve = JSON.parse(readFileSync(new URL('../public/data/user_curve.json', import.meta.url), 'utf8'))

describe('maturityAt (kurva User-Based ML-1M)', () => {
  it('belum ada riwayat: tidak ada nilai', () => {
    expect(maturityAt(curve, 0)).toBeNull()
  })
  it('naik dan tidak pernah turun saat film bertambah', () => {
    let prev = 0
    for (let n = 1; n <= 80; n++) {
      const m = maturityAt(curve, n)!
      expect(m).toBeGreaterThanOrEqual(prev)
      expect(m).toBeLessThanOrEqual(1)
      prev = m
    }
  })
  it('sesuai angka kurva: sekitar 58% di 1 film dan 86% di threshold', () => {
    expect(maturityAt(curve, 1)).toBeCloseTo(0.58, 1)
    expect(maturityAt(curve, curve.threshold)).toBeCloseTo(0.86, 1)
  })
})

describe('changeLog (film yang berganti di Untukmu)', async () => {
  const { parseKnn } = await import('../src/lib/recommender')
  const { changeLog } = await import('../src/lib/useRecs')
  const buf = readFileSync(new URL('../public/data/knn.bin', import.meta.url))
  const knn = parseKnn(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
  const parity: { history: number[] }[] = JSON.parse(readFileSync(new URL('./fixtures/parity.json', import.meta.url), 'utf8'))

  it('satu langkah per film tambahan, jumlah masuk <= K', () => {
    const h = parity.find((p) => p.history.length >= 10)!.history.slice(0, 10)
    const log = changeLog(knn, h, 12)
    expect(log.map((c) => c.n)).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10])
    for (const c of log) {
      expect(c.entered.length).toBeLessThanOrEqual(12)
      expect(c.left).not.toContain(h[c.n - 1])
    }
  })

  it('rata-rata perubahan menurun seperti hasil ekspor Python', () => {
    const mean = (n: number) => {
      const v = parity.filter((p) => p.history.length >= n).map((p) => changeLog(knn, p.history.slice(0, n), 12).at(-1)!.entered.length)
      return v.reduce((a, b) => a + b, 0) / v.length
    }
    expect(mean(2)).toBeGreaterThan(mean(5))
    expect(mean(5)).toBeGreaterThan(mean(15))
    expect(curve.churn.steps[0].mean).toBeGreaterThan(curve.churn.steps.at(-1)!.mean)
  })
})
