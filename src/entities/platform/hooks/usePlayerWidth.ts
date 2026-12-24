import { useLayoutEffect, useRef, useState } from 'react'

export function usePlayerWidth(minimum: number) {
  const container = useRef<HTMLDivElement>(null)
  const [fits, setFits] = useState<boolean>()

  useLayoutEffect(() => {
    const element = container.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => setFits(entry.contentRect.width >= minimum))
    observer.observe(element)
    return () => observer.disconnect()
  }, [minimum])

  return { container, fits }
}
