import { MenuIcon } from './Icons'

interface MenuButtonProps {
  isOpen: boolean
  onOpen: () => void
}

/** The ☰ button that slides the sidebar in; shown on narrow screens only (see index.css). */
export function MenuButton({ isOpen, onOpen }: MenuButtonProps) {
  return (
    <button
      type="button"
      className="menu-button"
      aria-label="Open menu"
      aria-controls="sidebar"
      aria-expanded={isOpen}
      onClick={onOpen}
    >
      <MenuIcon />
    </button>
  )
}
