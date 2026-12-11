import { AnimatePresence, motion } from 'motion/react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Changes } from './components/Changes'
import { Header } from './components/Header'
import { NewFilmPanel } from './components/NewFilmPanel'
import { Row } from './components/Row'
import { DataContext, loadData, useData, type Data } from './lib/data'
import { GENRE_ID } from './lib/ui'
import { useRecs } from './lib/useRecs'

const GENRE_ROWS = ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Horror', 'Animation', 'Romance', 'Thriller', 'Crime', 'Western', 'Documentary']
const PER_ROW = 20
const K_ROW = 12

export default function App() {
  const [data, setData] = useState<Data | null>(null)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    loadData(setProgress).then(setData).catch((e: Error) => setError(e.message))
  }, [])
  if (!data) return <Loading progress={progress} error={error} />
  return (
    <DataContext.Provider value={data}>
      <Catalog />
    </DataContext.Provider>
  )
}

function Catalog() {
  const { movies, popOrder, meta, newFilms } = useData()
  const thr = meta.thresholdUser
  const [history, setHistory] = useState<number[]>([])
  const watched = useMemo(() => new Set(history), [history])
  const toggle = useCallback((i: number) => {
    setHistory((h) => (h.includes(i) ? h.filter((x) => x !== i) : [...h, i]))
  }, [])
  const watch = useCallback((i: number) => setHistory((h) => (h.includes(i) ? h : [...h, i])), [])
  const recs = useRecs(history, K_ROW)
  const [openFilm, setOpenFilm] = useState<number | null>(null)
  const closeFilm = useCallback(() => setOpenFilm(null), [])
  const newSet = useMemo(() => new Set(newFilms.map((f) => f.i)), [newFilms])
  const accent = recs.warm ? 'var(--color-warm-strong)' : 'var(--color-cold)'

  // Baris genre: film terpopuler per genre, tanpa mengulang film yang sudah tampil di baris sebelumnya.
  const genreRows = useMemo(() => {
    const used = new Set<number>()
    return GENRE_ROWS.map((g) => {
      const items: { i: number }[] = []
      for (const i of popOrder) {
        if (items.length === PER_ROW) break
        if (!used.has(i) && !newSet.has(i) && movies.genres[i].includes(g)) { items.push({ i }); used.add(i) }
      }
      return { g, items }
    })
  }, [movies, popOrder, newSet])

  const n = history.length
  const left = thr - n
  const last = history.at(-1)
  const justIn = new Set(recs.changes.at(-1)?.entered ?? [])
  const forYou = recs.forYou.map((r) => (justIn.has(r.i) ? { ...r, badge: 'Baru masuk' } : r))
  const film = newFilms.find((f) => f.i === openFilm)

  return (
    <>
      <Header n={history.length} watched={watched} onWatch={watch} />
      <main className="pb-16 pt-4">
        {n > 0 && (
          <Row
            title={<span className="flex items-center gap-3">
              Untukmu
              <motion.span key={String(recs.warm)} initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
                className="rounded-full px-2.5 py-0.5 font-sans text-sm font-semibold text-white" style={{ background: accent }}>
                {recs.warm ? 'Warm' : 'Cold'}
              </motion.span>
            </span>}
            note={recs.warm
              ? `ItemKNN dari ${n} film yang kamu tonton. Sudah warm: film tambahan hanya sedikit memperbaiki daftar ini.`
              : `ItemKNN dari ${n} film yang kamu tonton. Masih cold: daftar ini masih banyak berubah, ` +
                `dan baru stabil setelah ${thr} film (${left} lagi).`}
            items={forYou}
            watched={watched}
            onToggle={toggle}
          >
            <Changes changes={recs.changes} K={K_ROW} />
          </Row>
        )}
        <Row
          title="Populer sekarang"
          note={n === 0
            ? 'Belum ada riwayat. Klik film yang pernah kamu tonton untuk mulai mendapat rekomendasi.'
            : 'Sama untuk semua orang, tidak bergantung pada riwayatmu.'}
          items={recs.popular}
          watched={watched}
          onToggle={toggle}
        />
        {n >= 2 && last !== undefined && (
          <Row title={`Karena kamu menonton ${movies.title[last]}`} items={recs.moreLike} watched={watched} onToggle={toggle} />
        )}
        {history.length > 0 && (
          <Row
            title="Riwayatmu"
            items={[...history].reverse().map((i) => ({ i }))}
            watched={watched}
            onToggle={toggle}
            action={<button onClick={() => setHistory([])} className="mr-2 text-sm text-mute underline-offset-2 hover:text-ink hover:underline">Hapus semua</button>}
          />
        )}
        <Row
          title="Baru ditambahkan"
          note={`Simulasi film yang baru masuk katalog. Klik untuk melihat kapan ItemKNN mulai merekomendasikannya. Sampai ${meta.thresholdItem} penonton pun belum warm.`}
          items={newFilms.map((f) => ({ i: f.i, badge: 'Cold' }))}
          watched={watched}
          onToggle={toggle}
          onOpen={setOpenFilm}
        />
        {genreRows.map(({ g, items }) => (
          <Row key={g} title={GENRE_ID[g] ?? g} items={items} watched={watched} onToggle={toggle} />
        ))}
      </main>
      <footer className="border-t border-line py-8 text-sm text-mute">
        <div className="mx-auto flex max-w-[90rem] flex-wrap justify-between gap-3 px-5 sm:px-10">
          <p>Demo Kapita Selekta Ilmu Komputer, Kelompok 6. Data MovieLens-1M dari GroupLens.</p>
          <a className="underline underline-offset-2 hover:text-ink" href="https://github.com/Adityamulyaf/recsys-cold-warm">Kode dan eksperimen</a>
        </div>
      </footer>
      <AnimatePresence>
        {film && <NewFilmPanel key={film.i} film={film} onClose={closeFilm} />}
      </AnimatePresence>
    </>
  )
}

function Loading({ progress, error }: { progress: number; error: string | null }) {
  return (
    <div className="grid min-h-screen place-items-center px-6">
      <div className="w-full max-w-xs">
        <p className="font-display text-2xl font-extrabold tracking-[-0.04em]">tonton</p>
        {error ? (
          <p className="mt-3 text-sm text-ember">{error}. Muat ulang halaman.</p>
        ) : (
          <div className="mt-4 h-1 overflow-hidden rounded-full bg-line">
            <div className="h-1 bg-ink transition-[width]" style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
        )}
      </div>
    </div>
  )
}
