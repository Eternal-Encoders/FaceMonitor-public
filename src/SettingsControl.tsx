import { IconButton, Status } from './MonitorUI'
import { Button } from '@skbkontur/react-ui/components/Button'
import { Input } from '@skbkontur/react-ui/components/Input'
import { Toggle } from '@skbkontur/react-ui/components/Toggle'
import { MenuItem } from '@skbkontur/react-ui/components/MenuItem'
import { Modal } from '@skbkontur/react-ui/components/Modal'
import { Select } from '@skbkontur/react-ui/components/Select'
import { IconSettingsGearRegular16 as Settings2 } from '@skbkontur/icons/IconSettingsGearRegular16'
import { useState } from 'react'
import type { FormEvent } from 'react'
import { confirmRuntime, experimentalNotes, MAX_ANALYSIS_FPS, missingModel, modelLabels, providerLabels, validFps } from './entities'
import type { Device, ModelId, RuntimeStatus, SavedSettings, Settings } from './entities'

function renderModelOption(id: ModelId) {
  const note = experimentalNotes[id]
  return <span className="model-option" data-model-id={id}>
    <span>{modelLabels[id]}</span>
    {note && <span className="model-option-note">{note}</span>}
  </span>
}

export function SettingsControl({ settings, analyzing, capturing, runtime, onSave }: {
  settings: SavedSettings; analyzing: boolean; capturing: boolean; runtime: RuntimeStatus | null | undefined; onSave: (settings: Settings) => void
}) {
  const [opened, setOpened] = useState(false)
  const [fps, setFps] = useState(String(settings.fps))
  const [limit, setLimit] = useState(settings.limitPreview)
  const [invalid, setInvalid] = useState(false)
  const [model, setModel] = useState(settings.model)
  const [device, setDevice] = useState(settings.device)
  const [loading, setLoading] = useState(false)
  const [runtimeError, setRuntimeError] = useState('')
  const runtimeChanged = model !== settings.model || device !== settings.device
  const unavailable = missingModel(model, runtime)
  const extended = runtime?.models.some(id => id !== 'afew' && id !== 'vgaf')
  const experiment = runtime && model && !unavailable ? experimentalNotes[model] : undefined
  const provider = device === 'gpu' ? runtime?.gpu : runtime?.cpuProvider
  const cannotSave = loading || unavailable || ((runtimeChanged || device === 'gpu') && !provider)

  function open() {
    setFps(String(settings.fps))
    setLimit(settings.limitPreview)
    setInvalid(false)
    setModel(settings.model)
    setDevice(settings.device)
    setRuntimeError('')
    setOpened(true)
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (cannotSave || model === null) return
    const value = Number(fps)
    if (!validFps(value)) {
      setInvalid(true)
      return
    }
    if (runtimeChanged) {
      if (!provider) return
      setLoading(true)
      setRuntimeError('')
      try {
        const response = await fetch('/api/runtime/load', {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model, device }),
        })
        const result: unknown = await response.json().catch(() => null)
        if (!response.ok) throw new Error(result && typeof result === 'object' && 'detail' in result && typeof result.detail === 'string'
          ? result.detail : 'Не удалось загрузить обработчик.')
        confirmRuntime(result, { model, device, provider })
      } catch (error) {
        setRuntimeError(error instanceof Error ? error.message : 'Не удалось загрузить обработчик.')
        return
      } finally {
        setLoading(false)
      }
    }
    onSave({ fps: value, limitPreview: limit, model, device })
    setOpened(false)
  }

  return <>
    <IconButton label="Настройки" onClick={open} icon={<Settings2 />} />
    {opened && <Modal width={500} aria-label="Настройки" disableClose={loading} onClose={() => setOpened(false)}>
      <Modal.Header>Настройки</Modal.Header>
      <Modal.Body>
        <form id="settings-form" className="form-stack" noValidate onSubmit={submit}>
          <div className="runtime-settings" data-extended={extended}>
            <div className="field">
              <span id="model-label">Модель мимики</span>
              <Select<ModelId, string> aria-labelledby="model-label" aria-describedby={experiment ? 'model-note' : undefined}
                width="100%" menuWidth="100%" value={model ?? undefined}
                placeholder="Выберите модель" error={unavailable} disabled={loading || !runtime}
                items={runtime?.models.map((id): [ModelId, string] => [id, modelLabels[id]]) ?? []}
                renderItem={renderModelOption} renderValue={(_, label) => <span className="model-value">{label ?? 'Выберите модель'}</span>}
                onValueChange={id => { setModel(id); setRuntimeError('') }} />
              {experiment && <p id="model-note" className="form-note">{experiment}</p>}
            </div>
            <div className="field">
              <span id="device-label">Обработчик</span>
              <Select<Device, string> aria-labelledby="device-label" width="100%" value={device} disabled={loading}
                items={[['cpu', runtime ? providerLabels[runtime.cpuProvider] : 'CPU'], runtime?.gpu
                  ? ['gpu', providerLabels[runtime.gpu]]
                  : <MenuItem key="gpu" disabled>GPU недоступен</MenuItem>]}
                renderValue={(value, label) => label ?? (value === 'gpu' ? 'GPU недоступен' : 'CPU')}
                onValueChange={value => { setDevice(value); setRuntimeError('') }} />
            </div>
          </div>
          <Status busy={loading || runtime === undefined} error={!loading && runtime === null}>{loading ? 'Загружаем модель и проверяем обработчик…'
            : runtime === undefined ? 'Проверяем доступные режимы CPU и GPU…'
            : runtime === null ? 'Не удалось получить сведения об обработчиках.'
            : runtime.gpu ? 'CPU и GPU прошли проверку.' : 'CPU прошёл проверку. GPU недоступен.'}</Status>
          {unavailable && <Status error>Сохранённая модель недоступна. Выберите другую модель.</Status>}
          {runtimeError && <Status error>{runtimeError}</Status>}
          <div className="field">
            <label htmlFor="analysis-fps">Частота анализа</label>
            <Input id="analysis-fps" type="number" min="1" max={MAX_ANALYSIS_FPS} step="1" value={fps} error={invalid} disabled={loading}
              aria-describedby={invalid ? 'fps-error' : undefined} width={128} suffix="FPS"
              onValueChange={(value) => { setFps(value); setInvalid(false) }} />
            {invalid && <Status error id="fps-error">Введите целое число от 1 до {MAX_ANALYSIS_FPS}.</Status>}
          </div>
          <Toggle id="preview-fps" checked={limit} disabled={loading} onValueChange={setLimit}
            comment="Действует для файлов и прямых ссылок. У встроенных плееров своя частота.">
            Использовать частоту анализа в предпросмотре
          </Toggle>
          {analyzing && (runtimeChanged || fps !== String(settings.fps)) && <Status>Сохранение перезапустит анализ MP4 и MJPEG.</Status>}
          {capturing && (runtimeChanged || fps !== String(settings.fps)) && <Status>Захват остановится. Веб-камеры и вкладки потребуется подключить заново.</Status>}
          {analyzing && !runtimeChanged && fps === String(settings.fps) && limit !== settings.limitPreview &&
            <Status>При сохранении анализ MJPEG перезапустится.</Status>}
        </form>
      </Modal.Body>
      <Modal.Footer gap={8}>
        <Button type="submit" form="settings-form" use="accent" loading={loading} disabled={cannotSave}>Сохранить</Button>
        <Button use="outline" disabled={loading} onClick={() => setOpened(false)}>Отмена</Button>
      </Modal.Footer>
    </Modal>}
  </>
}
