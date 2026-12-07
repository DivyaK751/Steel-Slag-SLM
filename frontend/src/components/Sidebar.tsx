import { useEffect } from 'react'

import type { ChatListItem } from '../chats/chatManager'
import { groupChats } from '../chats/groupChats'
import { ChatRow } from './ChatRow'
import { DatabaseIcon, FlaskIcon, LogoIcon, PlusIcon } from './Icons'

interface SidebarProps {
  chats: ChatListItem[] // newest first
  activeChatId: string | null // null while another page is open
  page: 'chat' | 'sources' | 'profile'
  onNewChat: () => void
  onOpenChat: (id: string) => void
  onRenameChat: (id: string, title: string) => void
  onDeleteChat: (id: string) => void
  onOpenSources: () => void
  onOpenProfile: () => void
  isOpen: boolean // on narrow screens the sidebar is a drawer; on wide ones it always shows
  onClose: () => void
}

/** The left column: brand, new chat, knowledge sources and the chat history. */
export function Sidebar(props: SidebarProps) {
  const { chats, activeChatId, page, onNewChat, onOpenChat, onRenameChat, onDeleteChat, onOpenSources, onOpenProfile } =
    props
  const { isOpen, onClose } = props

  useEffect(() => {
    if (!isOpen) return
    const closeOnEscape = (event: KeyboardEvent) => event.key === 'Escape' && onClose()
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [isOpen, onClose])

  return (
    <>
    <div className={isOpen ? 'sidebar-backdrop is-open' : 'sidebar-backdrop'} aria-hidden="true" onClick={onClose} />
    <aside id="sidebar" className={isOpen ? 'sidebar is-open' : 'sidebar'}>
      <div className="brand">
        <span className="brand-logo">
          <LogoIcon />
        </span>
        <div>
          <strong>SlagBot</strong>
          <span>Carbon Negative Solutions</span>
        </div>
      </div>
      <button type="button" className="sidebar-new" onClick={onNewChat}>
        <PlusIcon /> New chat
      </button>
      <button
        type="button"
        className={page === 'sources' ? 'sidebar-item is-active' : 'sidebar-item'}
        onClick={onOpenSources}
      >
        <DatabaseIcon /> Knowledge sources
      </button>
      <button
        type="button"
        className={page === 'profile' ? 'sidebar-item is-active' : 'sidebar-item'}
        onClick={onOpenProfile}
      >
        <FlaskIcon /> Slag profiles
      </button>
      <h2 className="sidebar-heading">Chats</h2>
      <nav className="chat-list">
        {chats.length === 0 && <p className="chat-empty">Your chats will appear here.</p>}
        {groupChats(chats).map((group) => (
          <section key={group.label} className="chat-group">
            <h3 className="chat-group-heading">{group.label}</h3>
            {group.chats.map((chat) => (
              <ChatRow
                key={chat.id}
                chat={chat}
                isActive={chat.id === activeChatId}
                onOpen={() => onOpenChat(chat.id)}
                onRename={(title) => onRenameChat(chat.id, title)}
                onDelete={() => onDeleteChat(chat.id)}
              />
            ))}
          </section>
        ))}
      </nav>
    </aside>
    </>
  )
}
