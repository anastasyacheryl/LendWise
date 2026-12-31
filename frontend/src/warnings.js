const FEW_LIKE_THIS = 'The model has seen few loans like this, so its estimate is less certain.';

const PLAIN = [
  [/^Loan amount \/ monthly income is above the training range and was capped/, `The loan is very large compared with the income. ${FEW_LIKE_THIS}`],
  [/^Instalment \/ monthly income is above the training range and was capped/, `The instalment is very large compared with the income. ${FEW_LIKE_THIS}`],
];

const plainText = (warning) => PLAIN.find(([pattern]) => pattern.test(warning))?.[1];

/** The warning in plain words. A warning without a plain version stays as it is. */
export const inPlainWords = (warning) => plainText(warning) ?? warning;

/** The original text of the warnings that are shown in plain words. */
export const technicalNotes = (warnings) => warnings.filter(plainText);
