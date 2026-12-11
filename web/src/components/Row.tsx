import { AnimatePresence } from 'motion/react'
import { useRef, type ReactNode } from 'react'
import { Poster } from './Poster'

interface Props {
  title: ReactNode
  note?: ReactNode
  action?: ReactNode
  items: { i: number; reason?: string; badge?: string }[]
  watched: ReadonlySet<number>
  onToggle: (i: number) => void
  accent?: string
  /** klik poster membuka sesuatu alih-alih menandai ditonton */
  onOpen?: (i: number) => void
  /** konten di bawah deretan poster */
  children?: ReactNode
}

/** Satu baris film yang bisa digeser ke samping. */
export function Row({ title, note, action, items, watched, onToggle, accent, onOpen, children }: Props) {
  const strip = useRef<HTMLOListElement>(null)
  const scroll = (dir: number) => strip.current?.scrollBy({ left: dir * strip.current.clientWidth * 0.8, behavior: 'smooth' })
  return (
    <section className="py-5">
      <div className="mx-auto flex max-w-[90rem] items-end justify-between gap-4 px-5 sm:px-10">
        <div className="min-w-0">
          <h2 className="font-display text-xl font-bold tracking-tight sm:text-[1.4rem]" style={{ color: accent }}>{title}</h2>
          {note && <p className="mt-0.5 text-sm text-mute">{note}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {action}
          <button onClick={() => scroll(-1)} aria-label="Geser ke kiri"
            className="hidden h-8 w-8 rounded-full border border-line text-lg leading-none text-mute hover:border-ink hover:text-ink sm:block">‹</button>
          <button onClick={() => scroll(1)} aria-label="Geser ke kanan"
            className="hidden h-8 w-8 rounded-full border border-line text-lg leading-none text-mute hover:border-ink hover:text-ink sm:block">›</button>
        </div>
      </div>
      <ol ref={strip} className="mx-auto mt-3 flex max-w-[90rem] snap-x gap-3 overflow-x-auto scroll-px-5 px-5 pb-2 [scrollbar-width:none] sm:scroll-px-10 sm:px-10">
        <AnimatePresence mode="popLayout" initial={false}>
          {items.map((r) => (
            <Poster key={r.i} i={r.i} watched={watched.has(r.i)} onToggle={onToggle} caption={r.reason} badge={r.badge} onOpen={onOpen} />
          ))}
        </AnimatePresence>
      </ol>
      {children && <div className="mx-auto max-w-[90rem] px-5 sm:px-10">{children}</div>}
    </section>
  )
}
