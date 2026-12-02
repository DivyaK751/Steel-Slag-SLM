// Unit words at the end of a column name, left out of the phrase shown to the user
const UNIT_WORDS = new Set(['pct', 'mpa', 'mm', 'um', 'min', 'c', 'kg', 'm3', 'd', 'days', 'ratio'])

/**
 * A detail the reader noted as missing, as words: a column name
 * ("concrete_performance.scm_replacement_pct") becomes "scm replacement"; a phrase stays.
 */
export function missingDetail(field: string): string {
  const name = field.includes('.') ? field.slice(field.lastIndexOf('.') + 1) : field
  if (!name.includes('_')) return name.trim()
  const words = name.toLowerCase().split('_').filter(Boolean)
  while (words.length > 1 && UNIT_WORDS.has(words.at(-1)!)) words.pop()
  return words.join(' ')
}

/** The follow-up a clicked suggestion starts in the message box, for the user to complete. */
export function followUpFor(field: string): string {
  return `Same question, but with ${missingDetail(field)} of `
}
