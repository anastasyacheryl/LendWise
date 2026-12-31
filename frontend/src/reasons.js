import { readable } from './format.js';

const SEVERITY = { approve: 0, review: 1, reject: 2 };

// One plain sentence for each decision rule, built from the rule's own value and limit.
const SENTENCES = {
  'Default risk band': ({ value, limit, result }) => {
    const risk = value.replace(/^PD /, '');
    const [, review, reject] = limit.match(/below (\S+), reject from (\S+)/) ?? [];
    if (!review) return `The default risk is ${risk}. Limit: ${limit}.`;
    return `The default risk is ${risk}. Loans from ${result === 'reject' ? `${reject} are rejected` : `${review} need a review`}.`;
  },
  'Residual income': ({ value, limit }) => `The income left after repayments is ${value}. It must be ${limit}.`,
  'Debt service ratio': ({ value, limit }) => `The debt service ratio is ${value}. It should be ${limit}.`,
  'Income against minimum wage': ({ value, limit }) => `The monthly income is ${value}. It should be ${limit}.`,
  'Income verification': ({ value }) => `The income check is “${readable(value)}”. The income must be confirmed.`,
  'Maximum tenure': ({ value, limit }) => `The tenure is ${value}. It must be ${limit}.`,
  'Financial education module': ({ value, limit }) =>
    `The loan amount is ${value}. A ${limit.replace(/^completed module needed/, 'completed financial education module is needed')}.`,
};

/** The rules that were not met, the most severe first. */
export function mainReasons(checks) {
  return checks
    .filter((check) => check.result !== 'approve')
    .sort((a, b) => SEVERITY[b.result] - SEVERITY[a.result])
    .map((check) => ({
      ...check,
      sentence: SENTENCES[check.rule]?.(check) ?? `${check.rule}: ${readable(check.value)}. Limit: ${check.limit}.`,
    }));
}
