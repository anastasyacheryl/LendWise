const BASE = '/api';

export class ApiError extends Error {
  constructor(code, message, fields = {}) {
    super(message);
    this.code = code;
    this.fields = fields;    // messages by form field, if the server names one
  }
}

function validationMessage(errors) {
  return errors
    .map(({ loc, msg }) => {
      const field = loc.filter((part) => !['body', 'application'].includes(part)).join(' ');
      return field ? `${field.replaceAll('_', ' ')}: ${msg}` : msg;
    })
    .join('; ');
}

function fieldMessages(errors) {
  return Object.fromEntries(errors
    .map(({ type, loc, msg }) => [type === 'instalment_too_low' ? 'monthly_payment_rm' : loc.at(-1), msg])
    .filter(([name]) => name !== 'application'));
}

// A failed request is never repeated: every retry would use more of the daily Gemini quota.
async function request(path, options) {
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch {
    throw new ApiError('offline', 'The server could not be reached. Check that the backend is running.');
  }
  const body = await response.json().catch(() => null);
  if (response.ok && body !== null) return body;
  const detail = body?.detail;
  if (Array.isArray(detail)) throw new ApiError('invalid', validationMessage(detail), fieldMessages(detail));
  if (detail?.code) throw new ApiError(detail.code, detail.message);
  throw new ApiError('offline', `The server did not answer correctly (status ${response.status}). Check that the backend is running.`);
}

const post = (path, body) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const runAgent = (message, application) => post('/agent', { message, application });
export const askPolicy = (question) => post('/ask', { question });
export const listChats = () => request('/chats');
export const listAssessments = () => request('/assessments');
export const getAssessment = (id) => request(`/assessments/${encodeURIComponent(id)}`);
export const reportUrl = (id) => `${BASE}/assessments/${encodeURIComponent(id)}/report`;
