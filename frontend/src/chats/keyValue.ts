/** A small key-value store: IndexedDB in the browser, a Map in tests. */
export interface KeyValueStore {
  get<T>(key: string): Promise<T | undefined>
  set(key: string, value: unknown): Promise<void>
  remove(key: string): Promise<void>
  /** Read, change and write one key in one step, so two saves can't overwrite each other. */
  update<T>(key: string, change: (value: T | undefined) => T): Promise<void>
}

const DB_NAME = 'steel-slag-chats'
const STORE_NAME = 'chats'

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1)
    request.onupgradeneeded = () => request.result.createObjectStore(STORE_NAME)
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

/** The browser's IndexedDB; it holds far more than localStorage's 5 MB, which process traces need. */
export function indexedDbStore(): KeyValueStore {
  let database: Promise<IDBDatabase> | null = null

  /** Run work in one transaction and resolve with its request's result once the transaction ends. */
  async function inTransaction<T>(
    mode: IDBTransactionMode,
    work: (store: IDBObjectStore) => IDBRequest | void,
  ): Promise<T> {
    database ??= openDatabase().catch((error: unknown) => {
      database = null // try opening again next time
      throw error
    })
    const db = await database
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(STORE_NAME, mode)
      const request = work(transaction.objectStore(STORE_NAME))
      transaction.oncomplete = () => resolve(request?.result as T)
      transaction.onerror = () => reject(transaction.error)
      transaction.onabort = () => reject(transaction.error)
    })
  }

  return {
    get: (key) => inTransaction('readonly', (store) => store.get(key)),
    set: (key, value) => inTransaction('readwrite', (store) => store.put(value, key)),
    remove: (key) => inTransaction('readwrite', (store) => store.delete(key)),
    update: (key, change) =>
      inTransaction('readwrite', (store) => {
        const read = store.get(key)
        read.onsuccess = () => void store.put(change(read.result), key)
      }),
  }
}

/** A store kept in memory; values are copied like IndexedDB copies them. */
export function memoryStore(): KeyValueStore {
  const items = new Map<string, unknown>()
  return {
    get: async <T,>(key: string) => structuredClone(items.get(key)) as T | undefined,
    set: async (key, value) => void items.set(key, structuredClone(value)),
    remove: async (key) => void items.delete(key),
    update: async <T,>(key: string, change: (value: T | undefined) => T) =>
      void items.set(key, structuredClone(change(structuredClone(items.get(key)) as T | undefined))),
  }
}
