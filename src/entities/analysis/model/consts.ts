import * as colors from '@skbkontur/colors/tokens-default/dark'

export const expressions = {
  anger: 'Злость',
  contempt: 'Презрение',
  disgust: 'Отвращение',
  fear: 'Страх',
  happiness: 'Радость',
  neutral: 'Нейтральное',
  sadness: 'Грусть',
  surprise: 'Удивление',
}

export const expressionColors = {
  anger: colors.customizableHeavyRed,
  contempt: colors.customizableHeavyViolet,
  disgust: colors.customizableHeavyGreen,
  fear: colors.customizableHeavyPurple,
  happiness: colors.customizableHeavyYellow,
  neutral: colors.shapeBoldNeutralSolid,
  sadness: colors.customizableHeavyBlue,
  surprise: colors.customizableHeavyMint,
} satisfies Record<keyof typeof expressions, string>

export const expressionIds = Object.keys(expressions)
  .filter((key): key is keyof typeof expressions => Object.hasOwn(expressions, key))
