import { STREAM_CUT_MESSAGE } from '../api/chatStream'
import { applyEvent, type ChatMessage } from '../hooks/useChat'
import { indexedDbStore, type KeyValueStore } from './keyValue'

const INDEX_KEY = 'chat-index'
const LEGACY_KEY = 'steel-slag-live-chat' // where the single saved chat lived before chat history
export const MAX_CHATS = 100 // older chats are dropped, newest kept

/** What the sidebar lists for one chat. Its id is also the backend's session id. */
export interface ChatSummary {
  id: string
  title: string | null // null until the first message
  createdAt: number
  updatedAt: number
}

/** One whole chat, as saved in the browser. */
export interface ChatRecord extends ChatSummary {
  messages: ChatMessage[]
  lastForm?: unknown // the last question's form, sent back so follow-ups work after a restart
}

let browserStore: KeyValueStore | null = null
function defaultStore(): KeyValueStore {
  return (browserStore ??= indexedDbStore())
}

const chatKey = (id: string) => `chat:${id}`

function summaryOf({ id, title, createdAt, updatedAt }: ChatRecord): ChatSummary {
  return { id, title, createdAt, updatedAt }
}

const newestFirst = (a: ChatSummary, b: ChatSummary) => b.updatedAt - a.updatedAt

/** Every saved chat, newest first; none when storage can't be read. */
export async function listChats(store = defaultStore()): Promise<ChatSummary[]> {
  try {
    return [...((await store.get<ChatSummary[]>(INDEX_KEY)) ?? [])].sort(newestFirst)
  } catch {
    return []
  }
}

/** An answer cut off by a reload can't resume: end it with the cut-off message. */
export function endCutOffAnswers(record: ChatRecord): ChatRecord {
  const ended = record.messages.map((message) =>
    message.isDone ? message : applyEvent(message, { type: 'error', text: STREAM_CUT_MESSAGE, citations: [] }),
  )
  return { ...record, messages: ended }
}

/** The saved chat with this id, or null when there is none or it can't be read. */
export async function loadChat(id: string, store = defaultStore()): Promise<ChatRecord | null> {
  try {
    const record = await store.get<ChatRecord>(chatKey(id))
    return record ? endCutOffAnswers(record) : null
  } catch {
    return null
  }
}

/** Save a chat and list it; false when storage is full or blocked (the chat still works). */
export async function saveChat(record: ChatRecord, store = defaultStore()): Promise<boolean> {
  try {
    await store.set(chatKey(record.id), record)
    let dropped: ChatSummary[] = []
    await store.update<ChatSummary[]>(INDEX_KEY, (index = []) => {
      const chats = [summaryOf(record), ...index.filter((chat) => chat.id !== record.id)].sort(newestFirst)
      dropped = chats.slice(MAX_CHATS)
      return chats.slice(0, MAX_CHATS)
    })
    await Promise.all(dropped.map((chat) => store.remove(chatKey(chat.id))))
    return true
  } catch {
    return false
  }
}

/** Give a saved chat a new title; its place in the list stays the same. */
export async function renameChat(id: string, title: string, store = defaultStore()): Promise<boolean> {
  try {
    const record = await store.get<ChatRecord>(chatKey(id))
    return record ? await saveChat({ ...record, title }, store) : false
  } catch {
    return false
  }
}

/** Remove a chat and its messages for good. */
export async function deleteChat(id: string, store = defaultStore()): Promise<void> {
  try {
    await store.remove(chatKey(id))
    await store.update<ChatSummary[]>(INDEX_KEY, (index = []) => index.filter((chat) => chat.id !== id))
  } catch {
    // Storage blocked: nothing was saved to delete
  }
}

/**
 * Move the one chat kept in localStorage before chat history into the history, once.
 * The old key stays if saving fails, so the chat is not lost.
 */
export async function importLegacyChat(storage: Storage = localStorage, store = defaultStore()): Promise<void> {
  let stored: string | null
  try {
    stored = storage.getItem(LEGACY_KEY)
  } catch {
    return // localStorage blocked
  }
  if (!stored) return
  let chat: { sessionId?: string; title?: string | null; messages?: ChatMessage[] }
  try {
    chat = JSON.parse(stored) as typeof chat
  } catch {
    chat = {} // unreadable: nothing to move
  }
  if (chat.sessionId && Array.isArray(chat.messages) && chat.messages.length > 0) {
    const now = Date.now()
    const record = { id: chat.sessionId, title: chat.title ?? null, createdAt: now, updatedAt: now, messages: chat.messages }
    if (!(await saveChat(record, store))) return
  }
  storage.removeItem(LEGACY_KEY)
}
