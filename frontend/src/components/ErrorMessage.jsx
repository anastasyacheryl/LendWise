import Icon from './Icon.jsx';

const TITLES = {
  gemini_rate_limit: 'Gemini request limit reached',
  agent_failed: 'The agent could not finish',
  policy_failed: 'The question could not be answered',
  not_ready: 'The assistant is not set up',
  storage: 'The database is not available',
  invalid: 'Please check the values',
  not_found: 'Not found',
};

export default function ErrorMessage({ error, children }) {
  if (!error) return null;
  return (
    <div className="notice error" role="alert" data-code={error.code}>
      <Icon name="alert" />
      <div>
        <strong>{TITLES[error.code] ?? 'Server not available'}</strong>
        <p>{error.message}</p>
        {children}
      </div>
    </div>
  );
}
