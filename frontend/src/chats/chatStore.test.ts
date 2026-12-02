import { describe, expect, it } from 'vitest'

import { STREAM_CUT_MESSAGE } from '../api/chatStream'
import type { ChatMessage } from '../hooks/useChat'
import {
  MAX_CHATS,
  deleteChat,
  importLegacyChat,
  listChats,
  loadChat,
  renameChat,
  saveChat,
  type ChatRecord,
} from './chatStore'
import { memoryStore, type KeyValueStore } from './keyValue'

const QUESTION: ChatMessage = {
  id: 'u1',
  role: 'user',
  text: 'Strength at 20% BOF?',
  thinking: '',
  citations: [],
  isError: false,
  isDone: true,
}
const ANSWER: ChatMessage = { ...QUESTION, id: 'a1', role: 'assistant', text: 'About 40 MPa' }

function chat(id: string, updatedAt: number, messages = [QUESTION, ANSWER]): ChatRecord {
  return { id, title: `Chat ${id}`, createdAt: updatedAt, updatedAt, messages }
}

function memoryStorage(entries: Record<string, string> = {}): Storage {
  const items = new Map(Object.entries(entries))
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

describe('chat store', () => {
  it('lists saved chats newest first and loads each one whole', async () => {
    const store = memoryStore()
    await saveChat(chat('old', 1), store)
    await saveChat(chat('new', 2), store)

    expect((await listChats(store)).map((summary) => summary.id)).toEqual(['new', 'old'])
    expect((await loadChat('old', store))?.messages).toEqual([QUESTION, ANSWER])
  })

  it('lists a chat saved again once, in its new place', async () => {
    const store = memoryStore()
    await saveChat(chat('a', 1), store)
    await saveChat(chat('b', 2), store)
    await saveChat(chat('a', 3), store)

    expect((await listChats(store)).map((summary) => summary.id)).toEqual(['a', 'b'])
  })

  it('ends an answer cut off by a reload with the cut-off message', async () => {
    const store = memoryStore()
    await saveChat(chat('s1', 1, [QUESTION, { ...ANSWER, isDone: false }]), store)

    const answer = (await loadChat('s1', store))?.messages[1]

    expect(answer?.isDone).toBe(true)
    expect(answer?.isError).toBe(true)
    expect(answer?.text).toBe(`About 40 MPa\n\n${STREAM_CUT_MESSAGE}`)
  })

  it('renames a chat and keeps its messages', async () => {
    const store = memoryStore()
    await saveChat(chat('s1', 1), store)

    await renameChat('s1', 'BOF strength', store)

    expect((await listChats(store))[0].title).toBe('BOF strength')
    expect((await loadChat('s1', store))?.messages).toHaveLength(2)
  })

  it('deletes a chat from the list and the store', async () => {
    const store = memoryStore()
    await saveChat(chat('s1', 1), store)

    await deleteChat('s1', store)

    expect(await listChats(store)).toEqual([])
    expect(await loadChat('s1', store)).toBeNull()
  })

  it(`keeps only the newest ${MAX_CHATS} chats`, async () => {
    const store = memoryStore()
    for (let i = 0; i <= MAX_CHATS; i++) await saveChat(chat(`c${i}`, i), store)

    const listed = await listChats(store)

    expect(listed).toHaveLength(MAX_CHATS)
    expect(listed.at(-1)?.id).toBe('c1')
    expect(await loadChat('c0', store)).toBeNull()
  })

  it('reports a failed save instead of throwing', async () => {
    const broken: KeyValueStore = { ...memoryStore(), set: () => Promise.reject(new Error('quota')) }

    expect(await saveChat(chat('s1', 1), broken)).toBe(false)
  })
})

describe('importing the chat saved before chat history', () => {
  const LEGACY = JSON.stringify({ sessionId: 's1', title: 'Strength at 20% BOF?', messages: [QUESTION, ANSWER] })

  it('moves it into the history and clears the old key', async () => {
    const store = memoryStore()
    const storage = memoryStorage({ 'steel-slag-live-chat': LEGACY })

    await importLegacyChat(storage, store)

    expect((await listChats(store)).map((summary) => [summary.id, summary.title])).toEqual([
      ['s1', 'Strength at 20% BOF?'],
    ])
    expect(storage.getItem('steel-slag-live-chat')).toBeNull()
  })

  it('keeps the old key when saving fails', async () => {
    const broken: KeyValueStore = { ...memoryStore(), set: () => Promise.reject(new Error('quota')) }
    const storage = memoryStorage({ 'steel-slag-live-chat': LEGACY })

    await importLegacyChat(storage, broken)

    expect(storage.getItem('steel-slag-live-chat')).toBe(LEGACY)
  })

  it('drops an unreadable old chat without adding one', async () => {
    const store = memoryStore()
    const storage = memoryStorage({ 'steel-slag-live-chat': '{not json' })

    await importLegacyChat(storage, store)

    expect(await listChats(store)).toEqual([])
    expect(storage.getItem('steel-slag-live-chat')).toBeNull()
  })
})
