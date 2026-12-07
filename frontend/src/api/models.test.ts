import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiStartingError, fetchModelHealth, fetchModels, keepUsable } from './models'

function answer(status: number, body: unknown = {}) {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(body), { status })))
}

afterEach(() => vi.unstubAllGlobals())

describe('fetchModels', () => {
  it('returns the options once the API answers', async () => {
    const options = { models: [], reader_default: 'gemini-3.8-flash', answer_default: 'gemini-3.8-flash' }
    answer(200, options)

    await expect(fetchModels()).resolves.toEqual(options)
  })

  it('says the API is starting while the dev server cannot reach it', async () => {
    answer(502)
    await expect(fetchModels()).rejects.toBeInstanceOf(ApiStartingError)

    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    await expect(fetchModels()).rejects.toBeInstanceOf(ApiStartingError)
  })

  it('reports any other failure as an error', async () => {
    answer(500)
    const error = await fetchModels().catch((caught: Error) => caught)

    expect(error).not.toBeInstanceOf(ApiStartingError)
    expect((error as Error).message).toBe('Could not load the models (500).')
  })
})

describe('fetchModelHealth', () => {
  it('returns which models answered', async () => {
    answer(200, { 'qwen3-8b': true, 'qwen3-8b-ft': false })

    await expect(fetchModelHealth()).resolves.toEqual({ 'qwen3-8b': true, 'qwen3-8b-ft': false })
  })

  it('greys out nothing when the check itself fails', async () => {
    answer(500)
    await expect(fetchModelHealth()).resolves.toEqual({})

    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    await expect(fetchModelHealth()).resolves.toEqual({})
  })
})

describe('keepUsable', () => {
  const models = [
    { id: 'qwen3-8b', label: 'Qwen3 8B', supports_thinking: true },
    { id: 'gemini-3.8-flash', label: 'Gemini 3.8 Flash', supports_thinking: false },
  ]

  it('keeps a pick that is up or not checked', () => {
    expect(keepUsable('qwen3-8b', models, { 'qwen3-8b': true })).toBe('qwen3-8b')
    expect(keepUsable('gemini-3.8-flash', models, { 'qwen3-8b': false })).toBe('gemini-3.8-flash')
  })

  it('moves a pick that is down to the first model that is not', () => {
    expect(keepUsable('qwen3-8b', models, { 'qwen3-8b': false })).toBe('gemini-3.8-flash')
  })
})
