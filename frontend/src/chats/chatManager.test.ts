import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatEvent, ProcessTrace } from '../api/types'
import { createChatManager, MAX_STREAMING } from './chatManager'
import { listChats, loadChat, saveChat } from './chatStore'
import { memoryStore, type KeyValueStore } from './keyValue'

interface StreamCall {
  sessionId: string
  message: string
  signal: AbortSignal
  previous: unknown
  emit: (event: Partial<ChatEvent>) => void
  finish: () => void
}

/** A stand-in for streamChat that the test drives event by event. */
function fakeStream() {
  const calls: StreamCall[] = []
  const stream = (
    sessionId: string,
    message: string,
    _choice: unknown,
    onEvent: (event: ChatEvent) => void,
    signal: AbortSignal,
    previous: unknown = null,
  ) =>
    new Promise<void>((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')))
      const emit = (event: Partial<ChatEvent>) => onEvent({ type: 'token', text: '', citations: [], ...event })
      calls.push({ sessionId, message, signal, previous, emit, finish: resolve })
    })
  return { stream, calls }
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0))

function setup(store: KeyValueStore = memoryStore()) {
  const { stream, calls } = fakeStream()
  let id = 0
  const manager = createChatManager({ stream, store, legacyStorage: null, newId: () => `chat${++id}` })
  return { manager, calls, store }
}

afterEach(() => {
  vi.useRealTimers()
})

describe('chat manager', () => {
  it('keeps writing an answer into its own chat after switching to a new chat', async () => {
    const { manager, calls } = setup()
    const first = manager.getSnapshot().activeId
    void manager.send(first, 'Strength at 20% BOF?', null, 'Gemini')

    manager.newChat()
    calls[0].emit({ type: 'token', text: 'About 40 MPa' })

    const snapshot = manager.getSnapshot()
    expect(snapshot.activeId).not.toBe(first)
    expect(calls[0].signal.aborted).toBe(false)
    expect(snapshot.chats).toMatchObject([{ id: first, title: 'Strength at 20% BOF?', isStreaming: true }])

    calls[0].emit({ type: 'done' })
    calls[0].finish()
    await flush()
    await manager.open(first)
    const answer = manager.getSnapshot().active.record.messages[1]
    expect(answer).toMatchObject({ text: 'About 40 MPa', isDone: true, modelLabel: 'Gemini' })
    expect(manager.getSnapshot().chats[0].isStreaming).toBe(false)
  })

  it('stops an answer and keeps what was written', async () => {
    const { manager, calls } = setup()
    const id = manager.getSnapshot().activeId
    void manager.send(id, 'Why?', null, 'Gemini')
    calls[0].emit({ type: 'token', text: 'Because' })

    manager.stop(id)
    await flush()

    const { active } = manager.getSnapshot()
    expect(calls[0].signal.aborted).toBe(true)
    expect(active.isStreaming).toBe(false)
    expect(active.record.messages[1]).toMatchObject({ text: 'Because', isDone: true, stopped: true, isError: false })
  })

  it('shows a failed stream as an error on its answer', async () => {
    const store = memoryStore()
    const manager = createChatManager({
      stream: () => Promise.reject(new Error('The chat server answered 500.')),
      store,
      legacyStorage: null,
    })
    const id = manager.getSnapshot().activeId

    await manager.send(id, 'Why?', null, 'Gemini')

    expect(manager.getSnapshot().active.record.messages[1]).toMatchObject({
      text: 'The chat server answered 500.',
      isError: true,
      isDone: true,
    })
  })

  it(`writes at most ${MAX_STREAMING} answers at once, and one per chat`, () => {
    const { manager, calls } = setup()
    const first = manager.getSnapshot().activeId
    void manager.send(first, 'One', null, 'Gemini')
    expect(manager.canSend(first)).toBe(false)

    for (let i = 1; i < MAX_STREAMING; i++) {
      manager.newChat()
      void manager.send(manager.getSnapshot().activeId, `Q${i}`, null, 'Gemini')
    }
    manager.newChat()
    const extra = manager.getSnapshot().activeId
    void manager.send(extra, 'One too many', null, 'Gemini')

    expect(calls).toHaveLength(MAX_STREAMING)
    expect(manager.canSend(extra)).toBe(false)
    expect(manager.getSnapshot().isAtLimit).toBe(true)
  })

  it('saves while streaming at most once a second, and at the end', async () => {
    vi.useFakeTimers()
    const store = memoryStore()
    const set = vi.spyOn(store, 'set')
    const { manager, calls } = setup(store)
    const id = manager.getSnapshot().activeId
    void manager.send(id, 'Why?', null, 'Gemini')
    expect(set).toHaveBeenCalledTimes(1) // the question, at once

    calls[0].emit({ type: 'token', text: 'A' })
    calls[0].emit({ type: 'token', text: 'B' })
    expect(set).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(1000)
    expect(set).toHaveBeenCalledTimes(2)

    calls[0].emit({ type: 'done' })
    calls[0].finish()
    await vi.runAllTimersAsync()
    expect((await loadChat(id, store))?.messages[1]).toMatchObject({ text: 'AB', isDone: true })
  })

  it('deletes a chat that is answering, stopping its stream', async () => {
    const { manager, calls, store } = setup()
    const id = manager.getSnapshot().activeId
    void manager.send(id, 'Why?', null, 'Gemini')

    await manager.remove(id)
    await flush()

    expect(calls[0].signal.aborted).toBe(true)
    expect(manager.getSnapshot().chats).toEqual([])
    expect(manager.getSnapshot().activeId).not.toBe(id)
    expect(await listChats(store)).toEqual([])
  })

  it('renames a chat', async () => {
    const { manager, calls } = setup()
    const id = manager.getSnapshot().activeId
    void manager.send(id, 'Why?', null, 'Gemini')
    calls[0].finish()

    await manager.rename(id, '  BOF strength ')

    expect(manager.getSnapshot().chats[0].title).toBe('BOF strength')
  })

  it("sends the last question's form with the next message; small talk keeps it", async () => {
    const { manager, calls } = setup()
    const id = manager.getSnapshot().activeId
    const answer = async (index: number, form: Record<string, unknown>) => {
      calls[index].emit({ type: 'process', process: { form } as unknown as ProcessTrace })
      calls[index].finish()
      await flush()
    }
    const question = { message_type: 'question', search_query: 'BOF slag in concrete' }

    void manager.send(id, 'Strength of BOF concrete?', null, 'Gemini')
    await answer(0, question)
    void manager.send(id, 'Thanks!', null, 'Gemini')
    await answer(1, { message_type: 'small_talk', search_query: '' })
    void manager.send(id, 'And for EAF?', null, 'Gemini')

    expect(calls.map((call) => call.previous)).toEqual([null, question, question])
  })

  it('starts on the chat shown before a reload, listing every saved chat', async () => {
    const store = memoryStore()
    const message = { id: 'u1', role: 'user' as const, text: 'Hi', thinking: '', citations: [], isError: false, isDone: true }
    await saveChat({ id: 'old', title: 'Old', createdAt: 1, updatedAt: 1, messages: [message] }, store)
    await saveChat({ id: 'new', title: 'New', createdAt: 2, updatedAt: 2, messages: [message] }, store)
    const { manager } = setup(store)

    await manager.start('old')

    expect(manager.getSnapshot().chats.map((chat) => chat.id)).toEqual(['new', 'old'])
    expect(manager.getSnapshot().active.record.title).toBe('Old')
  })

  it('starts on an empty chat when the last one shown was deleted', async () => {
    const { manager } = setup()

    await manager.start('gone')

    expect(manager.getSnapshot().active.record.messages).toEqual([])
  })
})
