import type { CSSProperties } from 'react'

const CARD_GAP = 6 // px between the label and its card
const CARD_ROOM = 220 // px the card needs below the label; with less, it opens above
const CARD_WIDTH = 290 // px, a card's width (18rem) and its border

/**
 * Where the card goes, fixed to the window so a scrolling table never cuts it off or grows a
 * scrollbar for it: under the label, or above it near the bottom of the window.
 */
export function cardPlace(label: HTMLElement): CSSProperties {
  const box = label.getBoundingClientRect()
  const left = Math.max(8, Math.min(box.left, window.innerWidth - CARD_WIDTH - 8))
  return box.bottom + CARD_ROOM > window.innerHeight
    ? { left, bottom: window.innerHeight - box.top + CARD_GAP }
    : { left, top: box.bottom + CARD_GAP }
}
