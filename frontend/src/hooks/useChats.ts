import { useEffect, useSyncExternalStore } from 'react'

import { createChatManager } from '../chats/chatManager'

const ACTIVE_KEY = 'steel-slag-active-chat' // the chat shown, so a reload shows it again

// One manager for the tab, outside React, so answers keep streaming whichever chat is shown
const manager = createChatManager()
let isStarted = false

function readActiveId(): string | null {
  try {
    return localStorage.getItem(ACTIVE_KEY)
  } catch {
    return null // storage blocked: start on a new chat
  }
}

/** Every chat in this tab: the list, the chat shown, and what can be done with them. */
export function useChats() {
  const snapshot = useSyncExternalStore(manager.subscribe, manager.getSnapshot)

  useEffect(() => {
    // Once per tab, also under StrictMode's double effects; reads the shown chat before it is replaced
    if (isStarted) return
    isStarted = true
    void manager.start(readActiveId())
  }, [])

  useEffect(() => {
    try {
      localStorage.setItem(ACTIVE_KEY, snapshot.activeId)
    } catch {
      // Storage blocked: a reload opens a new chat
    }
  }, [snapshot.activeId])

  return {
    ...snapshot,
    canSend: manager.canSend,
    send: manager.send,
    stop: manager.stop,
    open: manager.open,
    newChat: manager.newChat,
    rename: manager.rename,
    remove: manager.remove,
  }
}
