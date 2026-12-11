import { AnimatePresence, motion } from 'motion/react'
import { useMemo } from 'react'
import { useData, type ReplayUser } from '../lib/data'
import { replayRanks } from '../lib/replay'
import { pct } from '../lib/ui'

const SHOW = 8
const tanggal = (iso: string) => new Date(iso).toLocaleDateString('id-ID', { day: 'numeric', month: 'long', year: 'numeric' })

/** Pilihan user test asli. Labelnya terbuka: ada yang berakhir HIT dan ada yang Miss. */
export function ReplayPicker({ onPick }: { onPick: (k: number) => void }) {
  const { replay, movies } = useData()
  return (
    <section className="mx-auto max-w-[90rem] px-5 pt-5 sm:px-10">
      <div className="rounded-xl border border-line p-4 sm:p-5">
        <h2 className="font-display text-lg font-bold tracking-tight">Coba user asli</h2>
        <p className="mt-0.5 max-w-2xl text-sm text-mute">
          Putar ulang riwayat orang sungguhan dari data test, lalu lihat apakah film yang benar-benar ia tonton
          berikutnya masuk 10 besar rekomendasinya.
        </p>
        <ul className="mt-3 flex flex-wrap gap-2">
          {replay.map((r, k) => (
            <li key={r.u}>
              <button onClick={() => onPick(k)}
                className="flex items-center gap-2 rounded-full border border-line py-1.5 pl-3 pr-2 text-sm hover:border-ink">
                <span>User {r.u}</span>
                <span className="text-mute">{movies.title[r.gt]}</span>
                <Verdict hit={r.hit} />
              </button>
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}

function Verdict({ hit, children }: { hit: boolean; children?: string }) {
  return (
    <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${hit ? 'bg-ink text-white' : 'bg-line text-ink'}`}>
      {children ?? (hit ? 'berakhir HIT' : 'berakhir Miss')}
    </span>
  )
}

interface Props { user: ReplayUser; N: number; setN: (n: number) => void; onExit: () => void }

/** Panel saat memutar ulang satu user: film berikutnya, peringkatnya di setiap N, HIT atau Miss. */
export function ReplayPanel({ user, N, setN, onExit }: Props) {
  const { knn, movies, meta, userCurve } = useData()
  const K = meta.K
  const ranks = useMemo(() => replayRanks(knn, user, user.steps.length), [knn, user])
  const rank = ranks[N - 1]
  const hit = rank <= K
  const max = user.steps.length
  const thr = meta.thresholdUser
  const hrThr = userCurve.knn.HR[userCurve.Ns.indexOf(thr)]
  const rows = ranks.slice(0, N).map((r, k) => ({ n: k + 1, r })).slice(-SHOW).reverse()
  const target = `${movies.title[user.gt]}${movies.year[user.gt] ? ` (${movies.year[user.gt]})` : ''}`

  return (
    <section className="mx-auto max-w-[90rem] px-5 pt-5 sm:px-10">
      <div className="rounded-xl border border-line p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="font-display text-lg font-bold tracking-tight">User {user.u} dari data test</h2>
            <p className="mt-0.5 max-w-2xl text-sm text-mute">
              Sebelum {tanggal(meta.gtDate)} ia menonton {user.hist.length} film. Film pertama yang ia tonton
              sesudahnya: <b className="font-semibold text-ink">{target}</b>. Film-filmnya ditambahkan satu per satu
              dalam urutan acak, seperti di eksperimen.
            </p>
          </div>
          <div className="flex shrink-0 gap-2">
            <button onClick={() => setN(N - 1)} disabled={N <= 1}
              className="rounded-full border border-line px-3 py-1.5 text-sm hover:border-ink disabled:opacity-40 disabled:hover:border-line">
              Mundur
            </button>
            <button onClick={() => setN(N + 1)} disabled={N >= max}
              className="rounded-full bg-ink px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-40">
              Tambah film berikutnya
            </button>
            <button onClick={onExit} className="rounded-full px-3 py-1.5 text-sm text-mute hover:text-ink">Selesai</button>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-baseline gap-x-4 gap-y-1" aria-live="polite">
          <p className="text-sm">
            Dengan <b className="tnum">{N}</b> film, {movies.title[user.gt]} ada di peringkat
          </p>
          <p className="tnum font-display text-3xl font-bold tracking-tight">#{rank.toLocaleString('id-ID')}</p>
          <Verdict hit={hit}>{hit ? `HIT, masuk ${K} besar` : `Miss, di luar ${K} besar`}</Verdict>
        </div>

        <ol className="mt-3 max-w-lg space-y-1">
          <AnimatePresence initial={false}>
            {rows.map(({ n, r }) => (
              <motion.li key={n} layout initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                className={`tnum grid grid-cols-[4.75rem_minmax(0,1fr)_4rem_2.5rem] gap-x-3 text-sm ${n === N ? '' : 'text-mute'}`}>
                <span>Film ke-{n}</span>
                <span className="truncate" title={movies.title[user.steps[n - 1]]}>+ {movies.title[user.steps[n - 1]]}</span>
                <span className="text-right">#{r.toLocaleString('id-ID')}</span>
                <span className={r <= K ? 'font-semibold text-ink' : ''}>{r <= K ? 'HIT' : 'Miss'}</span>
              </motion.li>
            ))}
          </AnimatePresence>
        </ol>

        <p className="mt-3 max-w-2xl text-xs text-faint">
          HIT berarti film itu masuk {K} besar. Di eksperimen, hanya {pct(hrThr)} user test yang mendapat HIT
          dengan {thr} film, jadi Miss adalah hasil yang paling umum. Contoh ini dipilih: tiga berakhir HIT dan
          tiga berakhir Miss.
        </p>
      </div>
    </section>
  )
}
