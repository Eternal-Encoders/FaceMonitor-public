import { ThemeFactory } from '@skbkontur/react-ui/lib/theming/ThemeFactory'
import { ThemeContext } from '@skbkontur/react-ui/lib/theming/ThemeContext'
import { DARK_THEME } from '@skbkontur/react-ui/lib/theming/themes/DarkTheme'
import * as colors from '@skbkontur/colors/tokens-default/dark'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './styles.css'

// В версии 6.8 переключатель наследует светлые цвета из BasicTheme.
const theme = ThemeFactory.create({
  switcherBg: colors.surfaceLow,
  switcherBorderColor: colors.lineNeutralPale,
  switcherSeparatorColor: colors.lineNeutralPale,
  switcherItemBg: 'transparent',
  switcherItemTextColor: colors.textNeutralSoft,
  switcherItemSelectedBg: colors.shapeSoftNeutralAlpha,
  switcherItemSelectedTextColor: colors.textNeutralHeavy,
  switcherItemPressedTextColor: colors.textNeutralHeavy,
}, DARK_THEME)

const tokens = {
  canvas: colors.surfaceLow,
  surface: colors.surfaceBase,
  border: colors.lineNeutralFaint,
  text: colors.textNeutralHeavy,
  muted: colors.textNeutralSoft,
  accent: colors.shapeBoldAccent,
  hover: colors.shapeFaintNeutralAlphaHover,
  'field-border': colors.lineNeutralPale,
  error: colors.textErrorHeavy,
  'ui-font': theme.baseFontFamily,
  'ui-size': theme.fontSizeSmall,
  'ui-line': theme.controlLineHeightSmall,
  'caption-size': theme.commentFontSizeSmall,
  'caption-line': theme.commentLineHeightSmall,
  'control-size': theme.controlHeightSmall,
  'radius': theme.btnBorderRadiusSmall,
  'radius-small': theme.tokenBorderRadiusSmall,
  'radius-panel': theme.popupBorderRadiusSmall,
  'focus': theme.borderColorFocus,
  'track': colors.shapeSoftNeutralAlpha,
  'panel': colors.surfaceHigh,
  'media-bg': colors.surfaceLow,
  'on-media': colors.textConstHeavyWhite,
}

// Контур выводит модальные и всплывающие окна вне корня приложения.
for (const [name, value] of Object.entries(tokens)) {
  document.documentElement.style.setProperty(`--${name}`, value)
}

createRoot(document.getElementById('root')!).render(
  <ThemeContext.Provider value={theme}>
    <App />
  </ThemeContext.Provider>,
)
