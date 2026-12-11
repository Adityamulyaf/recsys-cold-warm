import { AnimatePresence, motion } from 'motion/react'
import { useData } from '../lib/data'
import type { Change } from '../lib/useRecs'

const SHOW = 8
const fmt1 = (x?: number) => x?.toLocaleString('id-ID', { maximumFractionDigits: 1 }) ?? '-'

/** Berapa film di Untukmu yang berganti setiap kali satu film ditambahkan ke riwayat.
 *  Langkah terbaru di atas; pembandingnya rata-rata dari user test di eksperimen. */
export function Changes({ changes, K }: { changes: Change[]; K: number }) {
  const { meta, movies, userCurve } = useData()
  const thr = meta.thresholdUser
  const avg = (n: number) => userCurve.churn.steps.find((s) => s.n === n)?.mean
  const rows = changes.slice(-SHOW).reverse()

  if (rows.length === 0) {
    return (
      <p className="mt-3 text-sm text-mute">
        Tonton satu film lagi untuk melihat berapa film di daftar ini yang berganti.
      </p>
    )
  }
  const latest = rows[0]

  return (
    <div className="mt-4 max-w-2xl">
      <h3 className="text-sm font-semibold">Yang berganti setiap kamu menambah film</h3>
      <ol className="mt-2 space-y-1.5">
        <AnimatePresence initial={false}>
          {rows.map((c) => {
            const warm = c.n >= thr
            const color = warm ? 'var(--color-warm)' : 'var(--color-cold)'
            const a = avg(c.n)
            return (
              <motion.li key={c.n} layout initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                className={`grid grid-cols-[4.75rem_auto_1fr] items-center gap-3 text-sm ${c === latest ? '' : 'text-mute'}`}>
                <span className="tnum whitespace-nowrap">Film ke-{c.n}</span>
                <span className="flex gap-[3px]" role="img" aria-label={`${c.entered.length} dari ${K} film berganti`}>
                  {Array.from({ length: K }, (_, k) => (
                    <span key={k} className="h-3.5 w-2 rounded-[2px]"
                      style={{ background: k < c.entered.length ? color : 'var(--color-line)', opacity: c === latest ? 1 : 0.6 }} />
                  ))}
                </span>
                <span className="tnum min-w-0">
                  <b className="font-semibold">{c.entered.length}</b> dari {K} berganti
                  {a !== undefined && <span className="text-faint"> (biasanya {fmt1(a)})</span>}
                </span>
              </motion.li>
            )
          })}
        </AnimatePresence>
      </ol>
      {latest.left.length > 0 && (
        <p className="mt-3 text-sm text-mute">
          Keluar dari daftar: {latest.left.map((i) => movies.title[i]).join(', ')}.
        </p>
      )}
    </div>
  )
}
