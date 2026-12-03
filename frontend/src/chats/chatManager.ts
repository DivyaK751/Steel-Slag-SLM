import { streamChat } from '../api/chatStream'
import type { ChatEvent, ModelChoice } from '../api/types'
import {
  deleteChat,
  importLegacyChat,
  listChats,
  loadChat,
  renameChat,
  saveChat,
  type ChatRecord,
  type ChatSummary,
} from './chatStore'
import type { KeyValueStore } from './keyValue'
import { applyEvent, newMessage, type ChatMessage } from './messages'

export const MAX_STREAMING = 3 // answers written at once, across all chats
const SAVE_EVERY_MS = 1000 // while streaming, save each chat at most this often

/** One chat held in memory: its record, its status step, and whether it is answering. */
export interface LiveChat {
  record: ChatRecord
  status: string | null
  isStreaming: boolean
}

export interface ChatListItem extends ChatSummary {
  isStreaming: boolean
}

/** What the UI draws; replaced, never changed in place, so React sees each change. */
export interface ChatsSnapshot {
  chats: ChatListItem[] // saved chats with messages, newest first
  activeId: string
  active: LiveChat
  isAtLimit: boolean // MAX_STREAMING answers are being written
}

export interface ChatManagerOptions {
  stream?: typeof streamChat
  store?: KeyValueStore // left out: the browser's IndexedDB
  legacyStorage?: Storage | null // where the pre-history chat may be; null skips the import
  now?: () => number
  newId?: () => string
  saveEveryMs?: number
}

/**
 * Every chat open in this tab. Answers stream into their own chat whichever one is shown,
 * so switching chats or starting a new one never stops them; only stop() does.
 */
export function createChatManager(options: ChatManagerOptions = {}) {
  const stream = options.stream ?? streamChat
  const { store } = options
  const now = options.now ?? Date.now
  const newId = options.newId ?? (() => crypto.randomUUID())
  const saveEveryMs = options.saveEveryMs ?? SAVE_EVERY_MS

  const chats = new Map<string, LiveChat>()
  const controllers = new Map<string, AbortController>() // one per chat that is answering
  const saveTimers = new Map<string, ReturnType<typeof setTimeout>>()
  const listeners = new Set<() => void>()
  let summaries: ChatSummary[] = []
  let activeId = ''
  let snapshot: ChatsSnapshot

  function emptyChat(): LiveChat {
    const at = now()
    return { record: { id: newId(), title: null, createdAt: at, updatedAt: at, messages: [] }, status: null, isStreaming: false }
  }

  function publish() {
    snapshot = {
      chats: summaries.map((summary) => ({ ...summary, isStreaming: controllers.has(summary.id) })),
      activeId,
      active: chats.get(activeId)!,
      isAtLimit: controllers.size >= MAX_STREAMING,
    }
    listeners.forEach((listener) => listener())
  }

  function activate(chat: LiveChat) {
    chats.set(chat.record.id, chat)
    activeId = chat.record.id
    publish()
  }

  /** Change a chat in memory and in the list; a deleted chat stays deleted. */
  function change(id: string, update: (chat: LiveChat) => LiveChat) {
    const chat = chats.get(id)
    if (!chat) return
    const changed = update(chat)
    chats.set(id, changed)
    const { record } = changed
    if (record.messages.length > 0) {
      const summary = { id, title: record.title, createdAt: record.createdAt, updatedAt: record.updatedAt }
      summaries = [summary, ...summaries.filter((other) => other.id !== id)].sort((a, b) => b.updatedAt - a.updatedAt)
    }
    publish()
  }

  function updateMessage(id: string, messageId: string, update: (message: ChatMessage) => ChatMessage) {
    change(id, (chat) => ({
      ...chat,
      record: { ...chat.record, messages: chat.record.messages.map((m) => (m.id === messageId ? update(m) : m)) },
    }))
  }

  function saveNow(id: string) {
    clearTimeout(saveTimers.get(id))
    saveTimers.delete(id)
    const chat = chats.get(id)
    if (chat && chat.record.messages.length > 0) void saveChat(chat.record, store)
  }

  function saveSoon(id: string) {
    if (!saveTimers.has(id)) saveTimers.set(id, setTimeout(() => saveNow(id), saveEveryMs))
  }

  function canSend(id: string): boolean {
    return !controllers.has(id) && controllers.size < MAX_STREAMING
  }

  /** Send a message in a chat and stream its answer there (choice null: the backend's models). */
  async function send(id: string, text: string, choice: ModelChoice | null, modelLabel: string) {
    if (!canSend(id) || !chats.has(id)) return
    const answer = { ...newMessage('assistant'), modelLabel }
    const previous = chats.get(id)!.record.lastForm ?? null
    const controller = new AbortController()
    controllers.set(id, controller)
    change(id, (chat) => ({
      ...chat,
      isStreaming: true,
      record: {
        ...chat.record,
        title: chat.record.title ?? text,
        updatedAt: now(),
        messages: [...chat.record.messages, newMessage('user', text), answer],
      },
    }))
    saveNow(id)

    const onEvent = (event: ChatEvent) => {
      // The status line shows until the first piece of the answer arrives
      change(id, (chat) => ({ ...chat, status: event.type === 'status' ? event.text : null }))
      const form = event.process?.form
      if (form?.message_type === 'question') {
        // Like the backend, small talk keeps the earlier question for follow-ups
        change(id, (chat) => ({ ...chat, record: { ...chat.record, lastForm: form } }))
      }
      updateMessage(id, answer.id, (message) => applyEvent(message, event))
      saveSoon(id)
    }
    try {
      await stream(id, text, choice, onEvent, controller.signal, previous)
    } catch (error) {
      if (!controller.signal.aborted) {
        const message = error instanceof Error ? error.message : String(error)
        updateMessage(id, answer.id, (m) => applyEvent(m, { type: 'error', text: message, citations: [] }))
      }
    } finally {
      controllers.delete(id)
      change(id, (chat) => ({ ...chat, status: null, isStreaming: false }))
      saveNow(id)
    }
  }

  /** Stop a chat's answer, keeping what was written so far. */
  function stop(id: string) {
    const controller = controllers.get(id)
    if (!controller) return
    controller.abort()
    change(id, (chat) => ({
      ...chat,
      record: {
        ...chat.record,
        messages: chat.record.messages.map((m) => (m.isDone ? m : { ...m, isDone: true, stopped: true })),
      },
    }))
  }

  /** Show a chat, loading it from storage if this tab hasn't opened it yet. */
  async function open(id: string) {
    const shown = chats.get(id)
    if (shown) return activate(shown)
    const record = await loadChat(id, store)
    if (record) activate({ record, status: null, isStreaming: false })
  }

  /** Show an empty chat; the one shown already is kept if it is still empty. */
  function newChat() {
    if (chats.get(activeId)?.record.messages.length === 0) return
    activate(emptyChat())
  }

  async function rename(id: string, title: string) {
    const trimmed = title.trim()
    if (!trimmed) return
    summaries = summaries.map((summary) => (summary.id === id ? { ...summary, title: trimmed } : summary))
    if (chats.has(id)) {
      change(id, (chat) => ({ ...chat, record: { ...chat.record, title: trimmed } }))
      saveNow(id)
    } else {
      publish()
      await renameChat(id, trimmed, store)
    }
  }

  /** Delete a chat for good, stopping its answer first; deleting the shown chat shows a new one. */
  async function remove(id: string) {
    controllers.get(id)?.abort()
    controllers.delete(id)
    clearTimeout(saveTimers.get(id))
    saveTimers.delete(id)
    chats.delete(id)
    summaries = summaries.filter((summary) => summary.id !== id)
    if (id === activeId) activate(emptyChat())
    else publish()
    await deleteChat(id, store)
  }

  /** Load the saved chats and show preferredId if it is one of them, else an empty chat. */
  async function start(preferredId: string | null = null) {
    if (options.legacyStorage !== null) await importLegacyChat(options.legacyStorage ?? undefined, store)
    const saved = await listChats(store)
    // A chat sent in before the list loaded is kept, with its newer summary
    summaries = [...summaries, ...saved.filter((chat) => !summaries.some((other) => other.id === chat.id))]
    summaries.sort((a, b) => b.updatedAt - a.updatedAt)
    if (preferredId && summaries.some((summary) => summary.id === preferredId)) await open(preferredId)
    if (!chats.has(activeId)) activate(emptyChat())
  }

  activate(emptyChat()) // something to show before start() finishes

  return {
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => void listeners.delete(listener)
    },
    getSnapshot: () => snapshot,
    canSend,
    send,
    stop,
    open,
    newChat,
    rename,
    remove,
    start,
  }
}

export type ChatManager = ReturnType<typeof createChatManager>
