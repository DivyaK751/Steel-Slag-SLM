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
import { conversationFrom, useChat } from './hooks/useChat'
import { useModels } from './hooks/useModels'
import { useProfile } from './hooks/useProfile'
import { SAMPLE_CHATS } from './placeholder/sampleData'

const LIVE_CHAT_ID = 'live' // the chat being typed in now; the rest of the list is sample history
const NEW_CHAT_TITLE = 'New research chat'

export default function App() {
  const [saved] = useState(loadSavedChat) // the chat from before a reload, if any
  const { sessionId, messages, status, isStreaming, send, newChat, openChat } = useChat(saved)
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
  const [activeChatId, setActiveChatId] = useState(LIVE_CHAT_ID)
  const [liveTitle, setLiveTitle] = useState<string | null>(saved?.title ?? null)
  const [draft, setDraft] = useState<{ text: string; id: number } | null>(null) // a clicked suggestion
  // The live chat while a sample chat is open, so going back to it restores it
  const [parkedLive, setParkedLive] = useState<{ sessionId: string; messages: typeof messages } | null>(null)

  useEffect(() => {
    // Keep the live chat for the next reload; sample chats are never saved
    if (activeChatId === LIVE_CHAT_ID) saveChat({ sessionId, title: liveTitle, messages })
  }, [activeChatId, sessionId, liveTitle, messages])

  const activeSample = SAMPLE_CHATS.find((chat) => chat.id === activeChatId)
  const chatTitle = activeSample?.title ?? liveTitle ?? NEW_CHAT_TITLE
  const chats: ChatSummary[] = [{ id: LIVE_CHAT_ID, title: liveTitle ?? NEW_CHAT_TITLE, when: 'Just now' }, ...SAMPLE_CHATS]

  function startNewChat() {
    newChat()
    setLiveTitle(null)
    setParkedLive(null)
    setActiveChatId(LIVE_CHAT_ID)
    setPage('chat')
  }

  function openSidebarChat(id: string) {
    setPage('chat')
    if (id === activeChatId) return
    const sample = SAMPLE_CHATS.find((chat) => chat.id === id)
    if (!sample) {
      if (!parkedLive) return startNewChat()
      openChat(parkedLive.messages, parkedLive.sessionId)
      setParkedLive(null)
      setActiveChatId(LIVE_CHAT_ID)
      return
    }
    if (activeChatId === LIVE_CHAT_ID && messages.length > 0) setParkedLive({ sessionId, messages })
    openChat(conversationFrom(sample.question, sample.answer, sample.citations))
    setActiveChatId(id)
  }

  function sendMessage(text: string) {
    if (activeChatId === LIVE_CHAT_ID && !liveTitle) setLiveTitle(text)
    void send(text, models.choice, models.writerLabel)
  }

  return (
    <div className="app">
      <Sidebar
        chats={chats}
        activeChatId={page === 'chat' ? activeChatId : null}
        page={page}
        onNewChat={startNewChat}
        onOpenChat={openSidebarChat}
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
