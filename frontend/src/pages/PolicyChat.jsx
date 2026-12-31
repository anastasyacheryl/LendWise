import { useEffect, useState } from 'react';
import { askPolicy, listChats } from '../api.js';
import ErrorMessage from '../components/ErrorMessage.jsx';
import { when } from '../format.js';
import { slideIn } from '../slideIn.js';

const EXAMPLES = [
  'What is the maximum tenure for a personal financing product?',
  'Can a bank offer pre-approved personal financing?',
  'Who must complete a financial education module?',
];

function Exchange({ chat }) {
  return (
    <article className="exchange" ref={slideIn}>
      <h2>{chat.question}</h2>
      {chat.covered ? (
        <ul>
          {chat.claims.map((claim) => (
            <li key={claim.text}>
              {claim.text}{' '}
              {claim.sources.map((s) => (
                <cite key={`${s.document}-${s.page}`} title={`Section ${s.section}`}>[{s.document}, p. {s.page}]</cite>
              ))}
            </li>
          ))}
        </ul>
      ) : <p>{chat.answer}</p>}
      {chat.warnings?.map((warning) => <p className="muted" key={warning}>{warning}</p>)}
      <p className="muted">{when(chat.created_at)}</p>
    </article>
  );
}

export default function PolicyChat() {
  const [chats, setChats] = useState([]);
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [historyError, setHistoryError] = useState(null);

  useEffect(() => {
    let current = true;
    listChats().then((data) => current && setChats(data), (failure) => current && setHistoryError(failure));
    return () => { current = false; };
  }, []);

  async function submit(event) {
    event.preventDefault();
    if (loading) return;
    setLoading(true);
    setError(null);
    try {
      const answer = await askPolicy(question);
      setChats((earlier) => [{ ...answer, created_at: new Date().toISOString() }, ...earlier]);
      setQuestion('');
    } catch (failure) {
      setError(failure);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <div className="page-head">
        <h1>Ask the policy, <em>get the page</em></h1>
        <p>Answers show the Bank Negara Malaysia (BNM) document and page they come from.</p>
      </div>
      <form className="ask" onSubmit={submit} aria-busy={loading}>
        <label htmlFor="question">Your question</label>
        <textarea id="question" rows="2" minLength={3} maxLength={1000} required disabled={loading} value={question}
          onChange={(e) => setQuestion(e.target.value)} />
        <div className="examples" role="group" aria-label="Example questions">
          {EXAMPLES.map((example) => (
            <button key={example} type="button" className="secondary" disabled={loading} onClick={() => setQuestion(example)}>{example}</button>
          ))}
        </div>
        <ErrorMessage error={error}><p>Your question is kept. Nothing is sent again until you ask.</p></ErrorMessage>
        <div className="actions">
          <button type="submit" disabled={loading}>{loading ? 'Searching…' : 'Ask'}</button>
          {loading && <span className="loading" role="status"><span className="spinner" />Reading the policy documents.</span>}
        </div>
        <p className="muted">Answers come only from three BNM documents: Personal Financing (2025), Fair Treatment of
        Financial Consumers (2024), and Product Transparency and Disclosure (2024). Each question is answered separately, so write it in full.</p>
      </form>
      <ErrorMessage error={historyError} />
      {chats.map((chat) => <Exchange key={`${chat.created_at}-${chat.question}`} chat={chat} />)}
    </>
  );
}
