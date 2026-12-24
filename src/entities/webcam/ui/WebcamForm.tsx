import { Select } from '@skbkontur/react-ui/components/Select'
import { useState } from 'react'
import { useWebcams } from '../hooks'
import type { WebcamFormProps } from '../model'

export function WebcamForm({ id, onConnect }: WebcamFormProps) {
  const devices = useWebcams()
  const [selected, setSelected] = useState('')
  const device = devices.find(({ deviceId }) => deviceId === selected)
  const disconnected = selected !== '' && !device
  const options = devices.map(({ deviceId, label }, index): [string, string] =>
    [deviceId, label || `Камера ${index + 1}`])
  if (disconnected) options.push([selected, 'Камера отключена'])
  return <form id={id} className="form-stack" onSubmit={(event) => {
    event.preventDefault()
    if (!disconnected) onConnect(device)
  }}>
    <div className="field">
      <span id="webcam-label">Камера</span>
      <Select<string, string> aria-labelledby="webcam-label" width="100%" menuWidth="100%" value={selected}
        error={disconnected} items={[['', 'Камера по умолчанию'], ...options]} onValueChange={setSelected} />
      {disconnected && <p role="alert">Подключите выбранную камеру или выберите другую из списка.</p>}
      <p className="form-note">Разрешите браузеру доступ к камере для предпросмотра. Микрофон не используется.</p>
      <p className="form-note">Кадры поступят на сервер только после нажатия «Запустить анализ».</p>
    </div>
  </form>
}
