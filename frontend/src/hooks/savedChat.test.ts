import { describe, expect, it } from 'vitest'

import { loadSavedChat, saveChat } from './savedChat'
import type { ChatMessage } from '../chats/messages'

function memoryStorage(): Storage {
  const items = new Map<string, string>()
  return {
    get length() {
      return items.size
    },
    clear: () => items.clear(),
    getItem: (key) => items.get(key) ?? null,
    key: (index) => [...items.keys()][index] ?? null,
    removeItem: (key) => void items.delete(key),
    setItem: (key, value) => void items.set(key, value),
  }
}

const QUESTION: ChatMessage = {
  id: 'u1',
  role: 'user',
  text: 'Strength at 20% BOF?',
  thinking: '',
  citations: [],
  isError: false,
  isDone: true,
}
const HALF_ANSWER: ChatMessage = { ...QUESTION, id: 'a1', role: 'assistant', text: 'About 40', isDone: false }

describe('saved chat', () => {
  it('comes back after a reload, with a cut-off answer marked finished', () => {
    const storage = memoryStorage()
    saveChat({ sessionId: 's1', title: 'Strength at 20% BOF?', messages: [QUESTION, HALF_ANSWER] }, storage)

    const chat = loadSavedChat(storage)

    expect(chat?.sessionId).toBe('s1')
    expect(chat?.title).toBe('Strength at 20% BOF?')
    expect(chat?.messages.map((message) => [message.text, message.isDone])).toEqual([
      ['Strength at 20% BOF?', true],
      ['About 40', true],
    ])
  })

  it('is cleared by an empty chat', () => {
    const storage = memoryStorage()
    saveChat({ sessionId: 's1', title: null, messages: [QUESTION] }, storage)
    saveChat({ sessionId: 's2', title: null, messages: [] }, storage)

    expect(loadSavedChat(storage)).toBeNull()
  })

  it('is ignored when the stored text is unreadable', () => {
    const storage = memoryStorage()
    storage.setItem('steel-slag-live-chat', '{not json')

    expect(loadSavedChat(storage)).toBeNull()
  })
})
