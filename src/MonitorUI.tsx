import type { ReactNode, ReactElement } from 'react'
import { Button } from '@skbkontur/react-ui/components/Button'
import { Hint } from '@skbkontur/react-ui/components/Hint'
import { Spinner } from '@skbkontur/react-ui/components/Spinner'
import { IconWarningCircleRegular16 } from '@skbkontur/icons/IconWarningCircleRegular16'
import { IconInfoCircleRegular16 } from '@skbkontur/icons/IconInfoCircleRegular16'

export function IconButton({ label, icon, disabled, onClick, use = 'outline' }: {
  label: string; icon: ReactElement; disabled?: boolean; onClick: () => void; use?: 'outline' | 'fill' | 'text'
}) {
  return <Hint text={label}>
    <Button use={use} icon={icon} aria-label={label} disabled={disabled} onClick={onClick} />
  </Hint>
}

export function Status({ children, error, busy, className = '', id }: {
  children: ReactNode; error?: boolean; busy?: boolean; className?: string; id?: string
}) {
  return <div id={id} className={`status ${className}`} role={error ? 'alert' : 'status'} data-error={Boolean(error)}>
    {error ? <IconWarningCircleRegular16 /> : busy ? <Spinner inline dimmed /> : <IconInfoCircleRegular16 />}
    <span>{children}</span>
  </div>
}

export function Metric({ children, hint, active }: { children: ReactNode; hint?: string; active?: boolean }) {
  const value = <span className="metric" data-active={active}>{children}</span>
  return hint ? <Hint text={hint}>{value}</Hint> : value
}
