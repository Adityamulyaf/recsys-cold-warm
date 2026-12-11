import Fuse from 'fuse.js'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useData } from '../lib/data'
import { pct, tempColor } from '../lib/ui'
import { maturityAt } from '../lib/useRecs'

export function Header({ n, watched, onWatch }: { n: number; watched: ReadonlySet<number>; onWatch: (i: number) => void }) {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-[90rem] items-center gap-4 px-5 py-3 sm:gap-8 sm:px-10">
        <a href="#" className="shrink-0 font-display text-2xl font-extrabold tracking-[-0.04em]">tonton</a>
        <Search watched={watched} onWatch={onWatch} />
        <Warmth n={n} />
      </div>
    </header>
  )
}

function Search({ watched, onWatch }: { watched: ReadonlySet<number>; onWatch: (i: number) => void }) {
  const { movies } = useData()
  const [q, setQ] = useState('')
  const fuse = useMemo(
    () => new Fuse(movies.title.map((t, i) => ({ i, t: `${t} ${movies.year[i] ?? ''}` })), { keys: ['t'], threshold: 0.35, ignoreLocation: true }),
    [movies],
  )
  const hits = useMemo(() => (q.trim().length < 2 ? [] : fuse.search(q.trim(), { limit: 8 }).map((r) => r.item.i)), [q, fuse])
  return (
    <div className="relative min-w-0 flex-1 sm:max-w-md">
      <label htmlFor="cari" className="sr-only">Cari film</label>
      <input id="cari" value={q} onChange={(e) => setQ(e.target.value)} autoComplete="off" placeholder="Cari film"
        onKeyDown={(e) => {
          if (e.key === 'Enter' && hits[0] !== undefined) { onWatch(hits[0]); setQ('') }
          if (e.key === 'Escape') setQ('')
        }}
        className="w-full rounded-full border border-line bg-paper px-4 py-2 text-[0.95rem] outline-none focus:border-ink focus:bg-white" />
      {hits.length > 0 && (
        <ul className="absolute left-0 right-0 z-40 mt-1 overflow-hidden rounded-xl border border-line bg-white">
          {hits.map((i) => (
            <li key={i}>
              <button onClick={() => { onWatch(i); setQ('') }}
                className="flex w-full items-baseline justify-between gap-3 px-4 py-2 text-left hover:bg-paper focus-visible:bg-paper">
                <span className="truncate">{movies.title[i]} <span className="text-faint">{movies.year[i]}</span></span>
                <span className="shrink-0 text-sm text-mute">{watched.has(i) ? 'Ditonton' : 'Tonton'}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/** Indikator cold -> warm: berapa film yang sudah diketahui sistem dan seberapa matang rekomendasinya. */
function Warmth({ n }: { n: number }) {
  const { meta, userCurve } = useData()
  const thr = meta.thresholdUser
  const warm = n >= thr
  const mat = maturityAt(userCurve, n)
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', close)
    document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('mousedown', close); document.removeEventListener('keydown', esc) }
  }, [open])
  const hr = (N: number) => pct(userCurve.knn.HR[userCurve.Ns.indexOf(N)])
  const matAt = (N: number) => pct(maturityAt(userCurve, N) ?? 0, 0)

  return (
    <div ref={box} className="relative ml-auto shrink-0">
      <button onClick={() => setOpen(!open)} aria-expanded={open}
        aria-label={`${warm ? 'Warm' : 'Cold'}, ${n} film ditonton${mat === null ? '' : `, kematangan ${pct(mat, 0)}`}. Lihat penjelasan.`}
        className="flex items-center gap-3 rounded-full border border-line py-1.5 pl-3 pr-4 hover:border-ink">
        <span className="flex gap-1" aria-hidden>
          {Array.from({ length: thr }, (_, k) => (
            <motion.span key={k} className="h-4 w-1.5 rounded-sm"
              animate={{ backgroundColor: k < n ? tempColor((k + 1) / thr) : 'var(--color-line)' }} transition={{ duration: 0.3 }} />
          ))}
        </span>
        <span className={`text-sm font-semibold ${warm ? 'text-warm-strong' : 'text-cold'}`}>{warm ? 'Warm' : 'Cold'}</span>
        <span className="tnum hidden text-sm text-mute sm:inline">
          {mat === null ? `0 dari ${thr} film` : `${n} film, matang ${pct(mat, 0)}`}
        </span>
      </button>
      <AnimatePresence>
        {open && (
          <motion.div initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }} transition={{ duration: 0.15 }}
            className="absolute right-0 z-40 mt-2 w-[min(22rem,calc(100vw-2.5rem))] rounded-xl border border-line bg-white p-4 text-sm leading-relaxed">
            <p className="font-semibold">Cold dan warm</p>
            <p className="mt-1 text-mute">
              ItemKNN sudah memberi rekomendasi sejak film pertama, tapi dengan sedikit riwayat daftarnya masih
              kurang tepat dan mudah berubah. Itu fase <b className="text-cold">cold</b>. Mulai {thr} film, tambahan
              riwayat hanya sedikit memperbaikinya: fase <b className="text-warm-strong">warm</b>.
            </p>
            <p className="mt-2 text-mute">
              Angkanya dari eksperimen kami di {meta.dataset.name} dengan {meta.testUsers.toLocaleString('id-ID')} user
              test. Akurasi ItemKNN (HR@10) naik dari {hr(1)} di 1 film ke {hr(thr)} di {thr} film, lalu hanya
              naik ke {hr(64)} di 64 film. Paper aslinya mendapat threshold {meta.paperUser}.
            </p>
            <p className="mt-2 text-mute">
              Matang = akurasi di jumlah film ini dibanding akurasi saat kurvanya sudah datar:
              {' '}{matAt(1)} di 1 film, {matAt(2)} di 2, {matAt(3)} di 3, {matAt(thr)} di {thr}.
            </p>
            <p className="mt-2 text-mute">
              Catatan: daftar populer mencapai HR@10 {pct(userCurve.pop.HR[0])} di data ini, lebih tinggi dari
              ItemKNN. Personalisasi di sini soal kecocokan dengan seleramu, bukan jaminan lebih akurat.
            </p>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
