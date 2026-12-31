import LABELS from './labels.json';

const money = new Intl.NumberFormat('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const dateTime = new Intl.DateTimeFormat('en-MY', {
  dateStyle: 'medium', timeStyle: 'short', timeZone: 'Asia/Kuala_Lumpur',
});

export const rm = (value) => `RM ${money.format(value)}`;
export const percent = (value) => `${(value * 100).toFixed(1)}%`;
export const when = (value) => dateTime.format(new Date(value));

// Category values from the API, also the ones in old records that the form no longer offers.
const LABEL_OF = Object.assign({}, ...Object.values(LABELS));
export const readable = (value) => LABEL_OF[value] ?? String(value).replaceAll('_', ' ');
