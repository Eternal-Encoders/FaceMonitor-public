import { useRef, useState } from 'react'
import type { PointerEvent } from 'react'

type Point = { x: number; y: number }
type SelectionGesture = { pointer: number; start: Point; initial: Set<string> }

export const SOURCE_CONTROLS = 'button:not(.player-label button), input, select, textarea, label, a, [role="dialog"], .source-menu-list'

export function useSourceSelection() {
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [box, setBox] = useState<{ left: number; top: number; width: number; height: number }>()
  const gesture = useRef<SelectionGesture | null>(null)

  function toggle(id: string) {
    setSelected((previous) => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  function begin(event: PointerEvent<HTMLElement>) {
    const target = event.target as Element
    if (!event.currentTarget.contains(target)) return
    if (event.button !== 0 || !event.isPrimary || !event.currentTarget.querySelector('[data-source-id]')) return
    const additive = event.shiftKey || event.ctrlKey || event.metaKey
    const overTile = Boolean(target.closest('[data-source-id]'))
    const grid = event.currentTarget.querySelector<HTMLElement>('.grid-viewport')
    const bounds = grid?.getBoundingClientRect()
    const overScrollbar = grid && bounds && target === grid && (event.clientX >= bounds.left + grid.clientWidth ||
      event.clientY >= bounds.top + grid.clientHeight)
    if (overScrollbar || target.closest(SOURCE_CONTROLS) || (overTile && !additive)) return

    event.preventDefault()
    gesture.current = { pointer: event.pointerId, start: { x: event.clientX, y: event.clientY }, initial: additive ? new Set(selected) : new Set() }
    event.currentTarget.setPointerCapture(event.pointerId)
    if (!additive) setSelected(new Set())
  }

  function move(event: PointerEvent<HTMLElement>) {
    const active = gesture.current
    if (!active || active.pointer !== event.pointerId) return

    const viewport = event.currentTarget.getBoundingClientRect()
    const end = { x: Math.max(viewport.left, Math.min(event.clientX, viewport.right)), y: Math.max(viewport.top, Math.min(event.clientY, viewport.bottom)) }
    const left = Math.min(active.start.x, end.x)
    const right = Math.max(active.start.x, end.x)
    const top = Math.min(active.start.y, end.y)
    const bottom = Math.max(active.start.y, end.y)
    if (right - left < 3 && bottom - top < 3 && !box) return

    setBox({ left, top, width: right - left, height: bottom - top })
    const next = new Set(active.initial)
    const clip = event.currentTarget.querySelector('.grid-viewport')?.getBoundingClientRect()
    if (!clip) return
    for (const tile of event.currentTarget.querySelectorAll<HTMLElement>('[data-source-id]')) {
      const rect = tile.getBoundingClientRect()
      const intersects = Math.max(left, clip.left, rect.left) < Math.min(right, clip.right, rect.right) &&
        Math.max(top, clip.top, rect.top) < Math.min(bottom, clip.bottom, rect.bottom)
      if (intersects) next.add(tile.dataset.sourceId!)
    }
    setSelected(next)
  }

  function finish(event: PointerEvent<HTMLElement>) {
    if (gesture.current?.pointer !== event.pointerId) return
    if (event.type === 'pointerup') move(event)
    gesture.current = null
    setBox(undefined)
  }

  return { selected, setSelected, toggle, box, begin, move, finish }
}
