import { motion } from 'motion/react'
import { useState } from 'react'
import { useData } from '../lib/data'
import { posterColor } from '../lib/ui'

export interface PosterProps {
  i: number
  watched: boolean
  onToggle: (i: number) => void
  caption?: string
  /** label kecil di poster, misalnya "Baru masuk" atau "Cold, 16 penonton" */
  badge?: string
  /** klik membuka sesuatu (panel film baru) alih-alih menandai ditonton */
  onOpen?: (i: number) => void
}

/** Poster film: menampilkan gambar asli dari posters.json dengan fallback blok warna saat offline/gagal muat. */
export function Poster({ i, watched, onToggle, caption, badge, onOpen }: PosterProps) {
  const { movies, posters } = useData()
  const title = movies.title[i]
  const posterUrl = posters[i]
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const showImg = Boolean(posterUrl && failedUrl !== posterUrl)
  const size = title.length > 34 ? 'text-[0.95rem]' : title.length > 18 ? 'text-[1.1rem]' : 'text-[1.3rem]'
  const action = onOpen ? 'Lihat perjalanannya' : watched ? 'Hapus dari riwayat' : 'Tonton'
  return (
    <motion.li layout="position" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
      transition={{ duration: 0.25 }} className="w-36 shrink-0 snap-start sm:w-40">
      <button
        onClick={() => (onOpen ? onOpen(i) : onToggle(i))}
        aria-pressed={onOpen ? undefined : watched}
        aria-label={`${title}${movies.year[i] ? ` (${movies.year[i]})` : ''}${badge ? `, ${badge}` : ''}. ${action}`}
        className="group block w-full text-left"
      >
        <span
          className="relative flex aspect-[2/3] flex-col justify-between overflow-hidden rounded-md p-3 text-white transition-transform duration-150 group-hover:-translate-y-0.5"
          style={{ background: posterColor(movies.movieId[i]) }}
        >
          {showImg ? (
            <>
              <img
                src={posterUrl!}
                alt=""
                loading="lazy"
                decoding="async"
                referrerPolicy="no-referrer"
                onError={() => setFailedUrl(posterUrl)}
                className="absolute inset-0 h-full w-full object-cover"
              />
              <span aria-hidden className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/85 via-black/15 to-black/35" />
              <span className="relative z-10 flex justify-end">
                {watched && <span className="rounded-full bg-white px-2 py-0.5 text-[0.7rem] font-semibold text-ink shadow-sm">Ditonton</span>}
                {badge && !watched && <span className="rounded-full bg-white px-2 py-0.5 text-[0.7rem] font-semibold text-ink shadow-sm">{badge}</span>}
              </span>
              <span className="relative z-10 mt-auto">
                <span className="line-clamp-2 block font-display text-sm font-bold leading-tight text-white drop-shadow">{title}</span>
                {movies.year[i] && <span className="mt-0.5 block text-xs text-white/80">{movies.year[i]}</span>}
              </span>
            </>
          ) : (
            <>
              <span className={`line-clamp-5 font-display font-bold leading-[1.05] tracking-[-0.01em] ${size}`}>{title}</span>
              <span className="flex flex-wrap items-center justify-between gap-1.5 text-xs text-white/70">
                {movies.year[i]}
                {watched && <span className="rounded-full bg-white px-2 py-0.5 text-[0.7rem] font-semibold text-ink">Ditonton</span>}
                {badge && !watched && <span className="rounded-full bg-white px-2 py-0.5 text-[0.7rem] font-semibold text-ink">{badge}</span>}
              </span>
            </>
          )}
          <span className="absolute inset-x-0 bottom-0 z-20 bg-ink px-3 py-2.5 text-sm font-semibold opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
            {action}
          </span>
        </span>
      </button>
      {caption && <p className="mt-1.5 line-clamp-2 text-xs leading-snug text-mute">{caption}</p>}
    </motion.li>
  )
}
