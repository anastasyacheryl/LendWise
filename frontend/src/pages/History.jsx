import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { listAssessments } from '../api.js';
import ErrorMessage from '../components/ErrorMessage.jsx';
import Outcome from '../components/Outcome.jsx';
import { percent, rm, when } from '../format.js';
import { slideIn } from '../slideIn.js';

export default function History() {
  const [assessments, setAssessments] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let current = true;
    listAssessments().then((data) => current && setAssessments(data), (failure) => current && setError(failure));
    return () => { current = false; };
  }, []);

  return (
    <>
      <div className="page-head">
        <h1>History</h1>
        <p>Open a saved assessment to see its reasons and PDF report.</p>
      </div>
      <ErrorMessage error={error} />
      {!assessments && !error && <p className="loading" role="status"><span className="spinner" />Loading…</p>}
      {assessments?.length === 0 && (
        <div className="empty">
          <p>No assessments yet.</p>
          <Link className="button" to="/assess">Start assessment</Link>
        </div>
      )}
      {assessments?.length > 0 && (
        <>
          <ul className="records">
            {assessments.map((a) => (
              <li key={a.assessment_id} ref={slideIn}>
                <Link to={`/assessments/${a.assessment_id}`}>
                  <Outcome value={a.outcome} />
                  <span className="record-loan"><strong>{rm(a.loan_amount_rm)}</strong> over {a.loan_duration_months} months</span>
                  <span>{a.probability_of_default === null ? 'No default risk' : <><strong>{percent(a.probability_of_default)}</strong> default risk</>}</span>
                  <time dateTime={a.created_at}>{when(a.created_at)}</time>
                </Link>
              </li>
            ))}
          </ul>
          <p className="muted">The 50 most recent assessments, in Malaysian time.</p>
        </>
      )}
    </>
  );
}
