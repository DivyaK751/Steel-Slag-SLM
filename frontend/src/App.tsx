import { useEffect, useState } from 'react'

import { fetchStats, statsLabel } from './api/stats'
import type { KnowledgeStats } from './api/types'

import { Composer } from './components/Composer'
import { KnowledgeSources } from './components/KnowledgeSources'
import { MessageList } from './components/MessageList'
import { Sidebar, type ChatSummary } from './components/Sidebar'
import { SlagProfilePage } from './components/SlagProfilePage'
import { WelcomeScreen } from './components/WelcomeScreen'
import { loadSavedChat, saveChat } from './hooks/savedChat'
import { useChat } from './hooks/useChat'
import { useModels } from './hooks/useModels'
import { useProfile } from './hooks/useProfile'

const LIVE_CHAT_ID = 'live' // the one chat in the list: the one being typed in now
const NEW_CHAT_TITLE = 'New research chat'

export default function App() {
  const [saved] = useState(loadSavedChat) // the chat from before a reload, if any
  const { sessionId, messages, status, isStreaming, send, newChat } = useChat(saved)
  const { profile, syncError, save } = useProfile(sessionId)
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
  const [liveTitle, setLiveTitle] = useState<string | null>(saved?.title ?? null)
  const [draft, setDraft] = useState<{ text: string; id: number } | null>(null) // a clicked suggestion

  useEffect(() => {
    // Keep the chat for the next reload
    saveChat({ sessionId, title: liveTitle, messages })
  }, [sessionId, liveTitle, messages])

  const chatTitle = liveTitle ?? NEW_CHAT_TITLE
  const chats: ChatSummary[] = [{ id: LIVE_CHAT_ID, title: chatTitle, when: 'Just now' }]

  function startNewChat() {
    newChat()
    setLiveTitle(null)
    setPage('chat')
  }

  function sendMessage(text: string) {
    if (!liveTitle) setLiveTitle(text)
    void send(text, models.choice, models.writerLabel)
  }

  return (
    <div className="app">
      <Sidebar
        chats={chats}
        activeChatId={page === 'chat' ? LIVE_CHAT_ID : null}
        page={page}
        onNewChat={startNewChat}
        onOpenChat={() => setPage('chat')}
        onOpenSources={() => setPage('sources')}
        onOpenProfile={() => setPage('profile')}
      />
      {page === 'sources' && <KnowledgeSources />}
      {page === 'profile' && <SlagProfilePage profile={profile} onSave={save} />}
      {page === 'chat' && (
        <main className="chat">
          <header className="chat-header">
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
                status={status}
                onFollowUp={(text) => setDraft({ text, id: Date.now() })}
              />
            )}
            <Composer
              isDisabled={isStreaming}
              models={models.models}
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
