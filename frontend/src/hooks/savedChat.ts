import type { ChatMessage } from '../chats/messages'

const STORAGE_KEY = 'steel-slag-live-chat'

/** The chat being typed in, kept in the browser so a reload shows it again. */
export interface SavedChat {
  sessionId: string
  title: string | null
  messages: ChatMessage[]
}

/**
 * The saved chat, or null when there is none or it can't be read. An answer cut off by the
 * reload is marked finished, so it doesn't wait for a stream that is gone.
 */
export function loadSavedChat(storage: Storage = localStorage): SavedChat | null {
  try {
    const stored = storage.getItem(STORAGE_KEY)
    if (!stored) return null
    const chat = JSON.parse(stored) as SavedChat
    if (!chat.sessionId || !Array.isArray(chat.messages)) return null
    return { ...chat, messages: chat.messages.map((message) => ({ ...message, isDone: true })) }
  } catch {
    return null // storage blocked, or the saved text is unreadable: start a fresh chat
  }
}

/** Keep the chat for the next reload; a chat with no messages clears what was kept. */
export function saveChat(chat: SavedChat, storage: Storage = localStorage) {
  try {
    if (chat.messages.length === 0) storage.removeItem(STORAGE_KEY)
    else storage.setItem(STORAGE_KEY, JSON.stringify(chat))
  } catch {
    // Storage full or blocked: the chat still works, it just won't survive a reload
  }
}
