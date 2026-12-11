import { motion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { useData, type NewFilm } from '../lib/data'
import { pct, posterColor } from '../lib/ui'

/** Panel samping: film yang dipura-purakan baru masuk katalog, dan apa yang terjadi
 *  saat jumlah penontonnya bertambah (sisi Item-Based). */
export function NewFilmPanel({ film, onClose }: { film: NewFilm; onClose: () => void }) {
  const { meta, movies, posters } = useData()
  const thr = meta.thresholdItem
  const [k, setK] = useState(0)
  const [imgFailed, setImgFailed] = useState(false)
  const step = film.steps[k]
  const posterUrl = posters[film.i]
  const maxHR = Math.max(...film.steps.map((s) => s.HR100), 0.01)
  const closeBtn = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    closeBtn.current?.focus()
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', esc)
    return () => document.removeEventListener('keydown', esc)
  }, [onClose])

  const last = film.steps.at(-1)!
  const firstTop100 = film.steps.find((s) => s.HR100 > 0)
  const title = movies.title[film.i]

  return (
    <div className="fixed inset-0 z-50">
      <motion.div className="absolute inset-0 bg-ink/30" onClick={onClose}
        initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
      <motion.aside role="dialog" aria-modal="true" aria-label={`Perjalanan ${title}`}
        initial={{ x: '100%' }} animate={{ x: 0 }} exit={{ x: '100%' }} transition={{ type: 'tween', duration: 0.22 }}
        className="absolute inset-y-0 right-0 flex w-[min(30rem,100vw)] flex-col overflow-y-auto bg-white">
        <div className="flex items-start gap-4 border-b border-line p-5">
          <span className="relative aspect-[2/3] w-16 shrink-0 overflow-hidden rounded" style={{ background: posterColor(movies.movieId[film.i]) }}>
            {posterUrl && !imgFailed && (
              <img
                src={posterUrl}
                alt=""
                referrerPolicy="no-referrer"
                onError={() => setImgFailed(true)}
                className="h-full w-full object-cover"
              />
            )}
          </span>
          <div className="min-w-0 flex-1">
            <p className="text-sm text-mute">Film baru (simulasi)</p>
            <h2 className="font-display text-xl font-bold leading-tight tracking-tight">{title}</h2>
            <p className="text-sm text-mute">{movies.year[film.i]}</p>
          </div>
          <button ref={closeBtn} onClick={onClose} aria-label="Tutup"
            className="h-8 w-8 shrink-0 rounded-full border border-line text-lg leading-none text-mute hover:border-ink hover:text-ink">×</button>
        </div>

        <div className="space-y-6 p-5 text-sm leading-relaxed">
          <p className="text-mute">
            Anggap film ini baru masuk katalog. ItemKNN hanya bisa menilai film dari siapa saja yang menontonnya,
            jadi geser jumlah penontonnya dan lihat kapan film ini mulai muncul di rekomendasi orang lain.
          </p>

          <div>
            <div className="flex items-baseline justify-between gap-3">
              <label htmlFor="viewers" className="font-semibold">
                <span className="tnum font-display text-2xl">{step.N.toLocaleString('id-ID')}</span> penonton
              </label>
              <span className="rounded-full bg-cold px-2.5 py-0.5 text-sm font-semibold text-white">Cold</span>
            </div>
            <input id="viewers" type="range" min={0} max={film.steps.length - 1} value={k}
              onChange={(e) => setK(Number(e.target.value))}
              aria-valuetext={`${step.N} penonton`}
              className="mt-3 w-full accent-[var(--color-ink)]" />
            <div className="tnum flex justify-between text-xs text-faint">
              <span>{film.steps[0].N}</span><span>{last.N}</span>
            </div>
          </div>

          <div>
            <p className="font-semibold">Seberapa sering muncul di rekomendasi</p>
            <p className="text-mute">
              Persentase user test yang mendapat film ini di Top-100 mereka, di setiap jumlah penonton.
            </p>
            <div className="mt-3 flex h-24 items-end gap-[3px]" role="img"
              aria-label={`Masuk Top-100 untuk ${pct(step.HR100)} user test di ${step.N} penonton`}>
              {film.steps.map((s, j) => (
                <button key={s.N} onClick={() => setK(j)} tabIndex={-1} aria-hidden
                  className="flex h-full flex-1 items-end" title={`${s.N} penonton: ${pct(s.HR100)}`}>
                  <span className="w-full rounded-t-[2px]" style={{
                    height: `${Math.max((s.HR100 / maxHR) * 100, 2)}%`,
                    background: j === k ? 'var(--color-cold)' : 'var(--color-line)',
                  }} />
                </button>
              ))}
            </div>
            <dl className="tnum mt-3 grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-line p-3">
                <dt className="text-mute">Masuk Top-10</dt>
                <dd className="font-display text-xl font-bold">{pct(step.HR10)}</dd>
              </div>
              <div className="rounded-lg border border-line p-3">
                <dt className="text-mute">Masuk Top-100</dt>
                <dd className="font-display text-xl font-bold">{pct(step.HR100)}</dd>
              </div>
            </dl>
          </div>

          <div>
            <p className="font-semibold">Dianggap mirip dengan</p>
            {step.neighbors.length ? (
              <p className="text-mute">{step.neighbors.slice(0, 6).map((j) => movies.title[j]).join(', ')}</p>
            ) : (
              <p className="text-mute">Belum ada. Tanpa penonton, film ini belum terhubung ke film lain.</p>
            )}
          </div>

          <div className="border-t border-line pt-4 text-mute">
            {firstTop100
              ? <p>Film ini pertama kali masuk Top-100 seseorang di {firstTop100.N} penonton.</p>
              : <p>Sampai {last.N} penonton, film ini belum pernah masuk Top-100 siapa pun.</p>}
            {last.N < thr && (
              <p className="mt-1">Data latih hanya punya {film.nTrain} penonton untuk film ini, jadi geserannya berhenti di {last.N}.</p>
            )}
            <p className="mt-2">
              Dari eksperimen kami, film baru rata-rata mulai masuk Top-100 di {meta.itemFirstTop100} penonton, dan
              sampai {thr} penonton kurvanya masih naik. Jadi threshold-nya {thr} atau lebih: belum warm di rentang
              yang kami ukur (paper: {meta.paperItem}). Film yang mirip sudah benar sejak awal, tapi skornya kalah
              dari film populer. Karena itu layanan streaming punya baris khusus film baru.
            </p>
          </div>
        </div>
      </motion.aside>
    </div>
  )
}
