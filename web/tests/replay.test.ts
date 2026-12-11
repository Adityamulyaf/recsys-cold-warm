import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import type { ReplayUser } from '../src/lib/data'
import { parseKnn } from '../src/lib/recommender'
import { chronoPrefix, replayRanks } from '../src/lib/replay'

const buf = readFileSync(new URL('../public/data/knn.bin', import.meta.url))
const knn = parseKnn(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
const users: ReplayUser[] = JSON.parse(readFileSync(new URL('../public/data/replay.json', import.meta.url), 'utf8'))

describe('Coba user asli', () => {
  it('ada contoh HIT dan contoh Miss', () => {
    expect(users.some((u) => u.hit)).toBe(true)
    expect(users.some((u) => !u.hit)).toBe(true)
  })

  it('peringkat film berikutnya di browser sama dengan Python di setiap N', () => {
    for (const u of users) expect(replayRanks(knn, u, u.steps.length)).toEqual(u.ranks)
  })

  it('label HIT/Miss sesuai peringkat: Miss tidak pernah masuk 10 besar', () => {
    for (const u of users.filter((x) => !x.hit)) expect(Math.min(...u.ranks)).toBeGreaterThan(10)
    for (const u of users.filter((x) => x.hit)) expect(u.ranks[3]).toBeLessThanOrEqual(10)
  })

  it('riwayat N film mengikuti urutan waktu asli dan bertingkat', () => {
    const u = users[0]
    const pos = (i: number) => u.hist.indexOf(i)
    const p5 = chronoPrefix(u, 5)
    expect(p5.map(pos)).toEqual([...p5.map(pos)].sort((a, b) => a - b))
    expect(new Set(chronoPrefix(u, 6))).toEqual(new Set([...p5, u.steps[5]]))
  })
})
