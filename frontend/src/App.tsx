import { useCallback, useEffect, useState } from 'react'

import { fetchStats, statsLabel } from './api/stats'
import type { KnowledgeStats } from './api/types'

import { Composer } from './components/Composer'
import { KnowledgeSources } from './components/KnowledgeSources'
import { MenuButton } from './components/MenuButton'
import { MessageList } from './components/MessageList'
import { UNTITLED_CHAT } from './components/ChatRow'
import { Sidebar } from './components/Sidebar'
import { SlagProfilePage } from './components/SlagProfilePage'
import { WelcomeScreen } from './components/WelcomeScreen'
import { useChats } from './hooks/useChats'
import { useModels } from './hooks/useModels'
import { useProfile } from './hooks/useProfile'

export default function App() {
  const chats = useChats()
  const { activeId, active } = chats
  const { messages } = active.record
  const { profile, syncError, save } = useProfile(activeId)
  const models = useModels()
  const isApiUp = models.models.length > 0
  const [stats, setStats] = useState<KnowledgeStats | null>(null)

  useEffect(() => {
    // Asked once the API answers (the models have loaded), so it never hits a starting server
    if (!isApiUp) return
    let isActive = true
    fetchStats()
      .then((loaded) => isActive && setStats(loaded))
      .catch(() => isActive && setStats(null)) // the count is a nicety: leave it out on failure
    return () => {
      isActive = false
    }
  }, [isApiUp])
  const [page, setPage] = useState<'chat' | 'sources' | 'profile'>('chat')
  const [draft, setDraft] = useState<{ text: string; id: number } | null>(null) // a clicked suggestion

  const [isSidebarOpen, setIsSidebarOpen] = useState(false) // the drawer on narrow screens
  const closeSidebar = useCallback(() => setIsSidebarOpen(false), [])
  const menuButton = <MenuButton isOpen={isSidebarOpen} onOpen={() => setIsSidebarOpen(true)} />

  const chatTitle = active.record.title ?? UNTITLED_CHAT

  function showPage(next: typeof page) {
    setPage(next)
    closeSidebar() // picking somewhere to go ends the drawer's job
  }

  function startNewChat() {
    chats.newChat() // an answer being written in the old chat keeps going
    showPage('chat')
  }

  function openChat(id: string) {
    void chats.open(id)
    showPage('chat')
  }

  function sendMessage(text: string) {
    void chats.send(activeId, text, models.choice, models.writerLabel)
  }

  return (
    <div className="app">
      <Sidebar
        chats={chats.chats}
        activeChatId={page === 'chat' ? activeId : null}
        page={page}
        onNewChat={startNewChat}
        onOpenChat={openChat}
        onRenameChat={(id, title) => void chats.rename(id, title)}
        onDeleteChat={(id) => void chats.remove(id)}
        onOpenSources={() => showPage('sources')}
        onOpenProfile={() => showPage('profile')}
        isOpen={isSidebarOpen}
        onClose={closeSidebar}
      />
      {page !== 'chat' && <div className="mobile-bar">{menuButton}</div>}
      {page === 'sources' && <KnowledgeSources />}
      {page === 'profile' && <SlagProfilePage profile={profile} onSave={save} />}
      {page === 'chat' && (
        <main className="chat">
          <header className="chat-header">
            {menuButton}
            <h1>{chatTitle}</h1>
            {stats && (
              <span className="indexed-pill" title={`${stats.passages.toLocaleString('en-US')} passages`}>
                {statsLabel(stats)}
              </span>
            )}
          </header>
          {syncError && <p className="form-error banner">{syncError}</p>}
          {models.loadError && <p className="form-error banner">{models.loadError}</p>}
          {models.isStarting && <p className="status-line banner">Starting the assistant… this takes about a minute.</p>}
          <div className="chat-body">
            {messages.length === 0 ? (
              <WelcomeScreen onPick={sendMessage} />
            ) : (
              <MessageList
                messages={messages}
                status={active.status}
                onFollowUp={(text) => setDraft({ text, id: Date.now() })}
              />
            )}
            {chats.isAtLimit && !active.isStreaming && (
              <p className="composer-notice">Three answers are being written; send when one finishes.</p>
            )}
            <Composer
              isDisabled={!chats.canSend(activeId)}
              isStreaming={active.isStreaming}
              onStop={() => chats.stop(activeId)}
              models={models.models}
              health={models.health}
              readerId={models.readerId}
              writerId={models.writerId}
              isThinking={models.isThinking}
              canThink={models.canThink}
              onReaderChange={models.setReaderId}
              onWriterChange={models.setWriterId}
              onThinkingChange={models.setIsThinking}
              onSend={sendMessage}
              draft={draft}
            />
            <p className="disclaimer">Answers cite indexed sources. Check figures before publishing.</p>
          </div>
        </main>
      )}
    </div>
  )
}
