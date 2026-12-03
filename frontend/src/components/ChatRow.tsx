import { useEffect, useRef, useState } from 'react'

import type { ChatListItem } from '../chats/chatManager'
import { ChatIcon } from './Icons'

export const UNTITLED_CHAT = 'New research chat'

interface ChatRowProps {
  chat: ChatListItem
  isActive: boolean
  onOpen: () => void
  onRename: (title: string) => void
  onDelete: () => void
}

/** One chat in the sidebar: opens it, shows a spinner while it answers, and a menu to rename or delete it. */
export function ChatRow({ chat, isActive, onOpen, onRename, onDelete }: ChatRowProps) {
  const [isMenuOpen, setIsMenuOpen] = useState(false)
  const [isRenaming, setIsRenaming] = useState(false)
  const isFinished = useRef(false) // Enter and the blur that follows must rename once
  const row = useRef<HTMLDivElement>(null)
  const title = chat.title ?? UNTITLED_CHAT

  useEffect(() => {
    // A click anywhere outside the row closes its menu
    if (!isMenuOpen) return
    const close = (event: MouseEvent) => {
      if (!row.current?.contains(event.target as Node)) setIsMenuOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [isMenuOpen])

  function finishRename(value: string | null) {
    if (isFinished.current) return
    isFinished.current = true
    setIsRenaming(false)
    if (value !== null && value.trim() && value.trim() !== title) onRename(value)
  }

  function startRename() {
    isFinished.current = false
    setIsMenuOpen(false)
    setIsRenaming(true)
  }

  function confirmDelete() {
    setIsMenuOpen(false)
    if (window.confirm(`Delete "${title}"? This can't be undone.`)) onDelete()
  }

  if (isRenaming) {
    return (
      <input
        className="chat-rename"
        aria-label="Chat name"
        defaultValue={title}
        autoFocus
        onFocus={(event) => event.currentTarget.select()}
        onKeyDown={(event) => {
          if (event.key === 'Enter') finishRename(event.currentTarget.value)
          if (event.key === 'Escape') finishRename(null)
        }}
        onBlur={(event) => finishRename(event.currentTarget.value)}
      />
    )
  }

  return (
    <div className="chat-row" ref={row}>
      <button type="button" className={isActive ? 'chat-link is-active' : 'chat-link'} onClick={onOpen}>
        <ChatIcon />
        <span className="chat-link-title">{title}</span>
      </button>
      <div className="chat-row-side">
        {chat.isStreaming && <span className="process-spinner" title="Answering…" aria-label="Answering" />}
        <button
          type="button"
          className="chat-menu-button"
          aria-label={`Options for ${title}`}
          aria-expanded={isMenuOpen}
          onClick={() => setIsMenuOpen(!isMenuOpen)}
        >
          ⋯
        </button>
      </div>
      {isMenuOpen && (
        <div className="chat-menu" role="menu">
          <button type="button" role="menuitem" onClick={startRename}>
            Rename
          </button>
          <button type="button" role="menuitem" className="is-danger" onClick={confirmDelete}>
            Delete
          </button>
        </div>
      )}
    </div>
  )
}
