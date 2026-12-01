/** A single-key shortcut (/, j, k) must not fire while the reader types in a field or holds a modifier. */
export function isShortcut(e: KeyboardEvent) {
  const t = e.target as HTMLElement | null
  const typing = !!t && (["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName) || t.isContentEditable)
  return !typing && !e.metaKey && !e.ctrlKey && !e.altKey
}
