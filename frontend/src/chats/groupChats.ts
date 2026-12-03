const DAY_MS = 24 * 60 * 60 * 1000

export interface ChatGroup<T> {
  label: string
  chats: T[]
}

/** Split chats (newest first) into Today, Yesterday, Previous 7 days and Older; empty groups are left out. */
export function groupChats<T extends { updatedAt: number }>(chats: T[], now = Date.now()): ChatGroup<T>[] {
  const today = new Date(now).setHours(0, 0, 0, 0) // local midnight
  const groups: ChatGroup<T>[] = [
    { label: 'Today', chats: [] },
    { label: 'Yesterday', chats: [] },
    { label: 'Previous 7 days', chats: [] },
    { label: 'Older', chats: [] },
  ]
  for (const chat of chats) {
    const index =
      chat.updatedAt >= today ? 0 : chat.updatedAt >= today - DAY_MS ? 1 : chat.updatedAt >= today - 7 * DAY_MS ? 2 : 3
    groups[index].chats.push(chat)
  }
  return groups.filter((group) => group.chats.length > 0)
}
