import { describe, expect, it } from 'vitest'

import { groupChats } from './groupChats'

const NOW = new Date(2026, 11, 2, 15, 0).getTime() // 3 pm local time
const at = (day: number, hour = 12) => new Date(2026, 11, day, hour).getTime()

describe('groupChats', () => {
  it('splits chats by local day, keeping their order and leaving out empty groups', () => {
    const chats = [
      { id: 'morning', updatedAt: at(2, 1) },
      { id: 'yesterday', updatedAt: at(1, 23) },
      { id: 'last week', updatedAt: at(25 - 30) }, // 25 November
      { id: 'old', updatedAt: at(1 - 30) }, // 1 November
    ]

    const groups = groupChats(chats, NOW).map((group) => [group.label, group.chats.map((chat) => chat.id)])

    expect(groups).toEqual([
      ['Today', ['morning']],
      ['Yesterday', ['yesterday']],
      ['Previous 7 days', ['last week']],
      ['Older', ['old']],
    ])
  })

  it('returns no groups for no chats', () => {
    expect(groupChats([], NOW)).toEqual([])
  })
})
