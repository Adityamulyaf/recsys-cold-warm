// Warna suhu: biru (cold) -> amber (warm) (t = 1 tepat di threshold).
export function tempColor(t: number): string {
  const x = Math.min(Math.max(0, t), 1)
  return `color-mix(in oklab, var(--color-cold) ${Math.round((1 - x) * 100)}%, var(--color-warm))`
}

// Warna poster: 10 warna tua yang jelas berbeda, dipilih per film (bukan per genre,
// supaya satu baris tidak seragam). Semua cukup gelap untuk teks putih.
const POSTER = [
  'oklch(0.36 0.09 255)', 'oklch(0.42 0.08 195)', 'oklch(0.40 0.08 150)', 'oklch(0.37 0.10 330)',
  'oklch(0.43 0.14 25)', 'oklch(0.50 0.11 70)', 'oklch(0.40 0.03 250)', 'oklch(0.34 0.08 290)',
  'oklch(0.46 0.09 115)', 'oklch(0.47 0.12 45)',
]
export function posterColor(movieId: number): string {
  const h = Math.imul(movieId, 2654435761) >>> 0   // hash Knuth, supaya film berurutan tidak berwarna sama
  return POSTER[(h >>> 16) % POSTER.length]
}

export const GENRE_ID: Record<string, string> = {
  Action: 'Aksi', Adventure: 'Petualangan', Animation: 'Animasi', "Children's": 'Anak', Comedy: 'Komedi',
  Crime: 'Kriminal', Documentary: 'Dokumenter', Drama: 'Drama', Fantasy: 'Fantasi', 'Film-Noir': 'Film noir',
  Horror: 'Horor', Musical: 'Musikal', Mystery: 'Misteri', Romance: 'Romansa', 'Sci-Fi': 'Fiksi ilmiah',
  Thriller: 'Thriller', War: 'Perang', Western: 'Western',
}

const nf = (d: number) => new Intl.NumberFormat('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d })
export const fmt = (x: number, d = 0) => nf(d).format(x)
export const pct = (x: number, d = 1) => `${nf(d).format(x * 100)}%`
