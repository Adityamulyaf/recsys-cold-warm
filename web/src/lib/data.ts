import { createContext, useContext } from 'react'
import { parseKnn, popularityOrder, type Knn } from './recommender'

export interface Meta {
  dataset: { name: string; users: number; items: number; interactions: number }
  gtDate: string
  testUsers: number
  ubParams: { k: number; shrink: number; alpha: number }
  K: number
  thresholdUser: number
  paperUser: string
  thresholdItem: number
  paperItem: string
  itemFirstTop100: number
  ibEvalSteps: number
}

export interface Movies {
  title: string[]
  year: (number | null)[]
  genres: string[][]
  movieId: number[]
  pop: number[]
  popRank: number[]
}

export interface UserCurve {
  Ns: number[]
  nUsers: number[]
  knn: { HR: number[]; HR_ci: number[]; NDCG: number[]; NDCG_ci: number[] }
  pop: { HR: number[]; NDCG: number[] }
  threshold: number
  /** rata-rata film Top-K yang berganti saat film ke-n ditambahkan */
  churn: { K: number; users: number; steps: { n: number; mean: number; median: number }[] }
}

/** Sisi Item-Based: film yang dipura-purakan baru, dengan N penonton di data latih. */
export interface NewFilm {
  i: number
  nTrain: number
  steps: { N: number; HR10: number; HR100: number; neighbors: number[] }[]
}

/** User test asli untuk "Coba user asli". */
export interface ReplayUser {
  u: number
  /** film pertama yang ditonton setelah tanggal batas (kunci jawaban) */
  gt: number
  /** seluruh riwayat sebelum tanggal batas; semuanya dikeluarkan dari kandidat, seperti di eksperimen */
  hist: number[]
  /** urutan film ditambahkan (permutasi acak dari hist) */
  steps: number[]
  /** peringkat gt versi Python di setiap N (untuk tes) */
  ranks: number[]
  hit: boolean
}

export interface Data {
  meta: Meta
  movies: Movies
  posters: (string | null)[]
  knn: Knn
  userCurve: UserCurve
  newFilms: NewFilm[]
  replay: ReplayUser[]
  popOrder: number[]
}

const url = (f: string) => `${import.meta.env.BASE_URL}data/${f}`

async function json<T>(f: string): Promise<T> {
  const r = await fetch(url(f))
  if (!r.ok) throw new Error(`Gagal memuat ${f} (${r.status})`)
  return r.json() as Promise<T>
}

/** knn.bin ~8,6 MB: dibaca bertahap supaya progresnya bisa ditampilkan. */
async function binary(f: string, onProgress: (p: number) => void): Promise<ArrayBuffer> {
  const r = await fetch(url(f))
  if (!r.ok || !r.body) throw new Error(`Gagal memuat ${f} (${r.status})`)
  const total = Number(r.headers.get('content-length')) || 8_812_000
  const reader = r.body.getReader()
  const chunks: Uint8Array[] = []
  let got = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    got += value.length
    onProgress(Math.min(got / total, 1))
  }
  const out = new Uint8Array(got)
  let off = 0
  for (const c of chunks) { out.set(c, off); off += c.length }
  return out.buffer
}

export async function loadData(onProgress: (p: number) => void): Promise<Data> {
  const [meta, movies, posters, userCurve, newFilms, replay, knnBuf] = await Promise.all([
    json<Meta>('meta.json'),
    json<Movies>('movies.json'),
    json<(string | null)[]>('posters.json').catch(() => [] as (string | null)[]),
    json<UserCurve>('user_curve.json'),
    json<NewFilm[]>('new_films.json'),
    json<ReplayUser[]>('replay.json'),
    binary('knn.bin', onProgress),
  ])
  const safePosters = posters.length === movies.title.length
    ? posters
    : new Array<string | null>(movies.title.length).fill(null)
  return { meta, movies, posters: safePosters, userCurve, newFilms, replay, knn: parseKnn(knnBuf), popOrder: popularityOrder(movies.pop) }
}

export const DataContext = createContext<Data | null>(null)
export function useData(): Data {
  const d = useContext(DataContext)
  if (!d) throw new Error('DataContext belum siap')
  return d
}
