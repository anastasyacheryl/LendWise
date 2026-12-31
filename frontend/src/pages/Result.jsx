import { useEffect, useState } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import { getAssessment, reportUrl } from '../api.js';
import Collapsible from '../components/Collapsible.jsx';
import ErrorMessage from '../components/ErrorMessage.jsx';
import Explanation from '../components/Explanation.jsx';
import FactorChart from '../components/FactorChart.jsx';
import Icon from '../components/Icon.jsx';
import Outcome from '../components/Outcome.jsx';
import RiskScale from '../components/RiskScale.jsx';
import RuleList, { Basis } from '../components/RuleList.jsx';
import Trace from '../components/Trace.jsx';
import { percent, readable, rm, when } from '../format.js';
import { mainReasons } from '../reasons.js';
import { slideIn } from '../slideIn.js';
import { inPlainWords, technicalNotes } from '../warnings.js';

// The outcome is shown above, so opening lines that only repeat it are left out. The saved text keeps them.
const explanationOf = (result) => (result.answer ?? result.explanation)
  .replace(/^Recommendation: [A-Z]+\.\s*/, '')
  .replace(/^\W*(?:outcome\W+)?(?:approve|review|reject)[^\w\n]*\n\s*/i, '');

// Type of work is no longer collected, so it only appears for older records.
const PROFILE = [
  ['education', 'Education'], ['home_ownership', 'Living situation'], ['verification_type', 'Income check'],
  ['employment_duration', 'Time in current job'], ['occupation_area', 'Type of work'],
];

function Figure({ label, value, note }) {
  return <div className="figure"><dt>{label}</dt><dd>{value}{note && <small>{note}</small>}</dd></div>;
}

function WhatIfTable({ result }) {
  const { application, prediction, affordability, decision, what_ifs: scenarios } = result;
  const rows = [
    { name: 'Submitted', ...application, probability_of_default: prediction.probability_of_default, affordability, decision },
    ...scenarios.map((scenario, index) => ({ name: `Scenario ${index + 1}`, ...scenario })),
  ];
  return (
    <section className="card" ref={slideIn}>
      <h2>What-if comparison</h2>
      <div className="scroll" role="region" aria-label="What-if comparison" tabIndex={0}>
        <table>
          <thead><tr><th></th><th>Amount</th><th>Tenure</th><th>Rate</th><th>Default risk</th><th>Instalment</th><th>Debt service ratio</th><th>Outcome</th></tr></thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.name}>
                <th scope="row">{row.name}</th>
                <td>{rm(row.loan_amount_rm)}</td>
                <td>{row.loan_duration_months} months</td>
                <td>{row.interest_rate_percent}%</td>
                <td>{percent(row.probability_of_default)}</td>
                <td>{rm(row.affordability.monthly_instalment_rm)}</td>
                <td>{percent(row.affordability.debt_service_ratio)}</td>
                <td><Outcome value={row.decision.outcome} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function Result() {
  const { id } = useParams();
  const fresh = useLocation().state?.result;
  const [stored, setStored] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let current = true;
    setStored(null);
    setError(null);
    getAssessment(id).then((data) => current && setStored(data), (failure) => current && setError(failure));
    return () => { current = false; };
  }, [id]);

  // If the database is down, a new result can still be shown from the agent's reply.
  const result = stored ?? (error && fresh?.assessment_id === id ? fresh : null);
  if (!result) return error ? <ErrorMessage error={error} /> : <p className="loading" role="status"><span className="spinner" />Loading…</p>;

  const { application, decision, prediction, affordability } = result;
  const hasReport = result.report_available ?? Boolean(result.report_file);
  const reasons = decision ? mainReasons(decision.checks) : [];
  const warnings = [...result.warnings, ...(prediction?.warnings ?? [])];
  return (
    <>
      <header className="verdict">
        <h1>System recommendation <strong className={decision?.outcome}>{decision?.outcome ?? 'No result'}</strong></h1>
        <p>The loan officer makes the final decision.</p>
      </header>

      {prediction && <RiskScale prediction={prediction} />}

      <div className="key-figures">
        {affordability && (
          <dl>
            <Figure label="Debt service ratio (DSR)" value={percent(affordability.debt_service_ratio)}
              note="The share of monthly income that goes to loan repayments." />
            <Figure label="Monthly instalment" value={rm(affordability.monthly_instalment_rm)} />
            <Figure label="Income left after repayments" value={rm(affordability.residual_income_rm)}
              note="Monthly income minus all loan repayments." />
          </dl>
        )}
        {hasReport ? <a className="button" href={reportUrl(id)}>Download PDF</a> : <span className="muted">No PDF report</span>}
      </div>

      {warnings.length > 0 && (
        <div className="notice error">
          <Icon name="alert" />
          <div>
            <strong>Please note</strong>
            <ul>{warnings.map((warning) => <li key={warning}>{inPlainWords(warning)}</li>)}</ul>
          </div>
        </div>
      )}

      {decision && (
        <section className="reasons">
          <h2>Main reasons</h2>
          {reasons.length === 0 ? <p>All {decision.checks.length} rules are met.</p> : (
            <ul>
              {reasons.map((reason) => (
                <li key={reason.rule}>
                  <Outcome value={reason.result} />
                  <span>{reason.sentence}</span>
                  <Basis check={reason} />
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      {prediction && affordability && decision && result.what_ifs.length > 0 && <WhatIfTable result={result} />}

      <section className="card tinted" ref={slideIn}>
        <h2>Explanation <span className="tag ai">Written by AI</span></h2>
        <p className="muted">The AI explains the result. It does not decide it.</p>
        <Explanation text={explanationOf(result)} />
      </section>

      <section className="more-details" aria-label="More details">
        {decision && (
          <Collapsible title="All decision rules" note={`${decision.checks.length - reasons.length} of ${decision.checks.length} met`}>
            <p className="muted">Fixed Python rules set the outcome: the most severe result counts. “Assumption” marks a limit chosen for this prototype.</p>
            <RuleList checks={decision.checks} />
          </Collapsible>
        )}
        {prediction && (
          <Collapsible title="What affects the default risk" note={`Top ${prediction.top_factors.length} factors`}>
            <p className="muted">Main SHAP factors. They show statistical association, not cause.</p>
            <FactorChart factors={prediction.top_factors} />
            {technicalNotes(warnings).map((note) => <p key={note} className="muted">Technical note: {note}</p>)}
          </Collapsible>
        )}
        <Collapsible title="BNM passages used" note={`${result.policy_passages.length} passages`}>
          {result.policy_passages.length === 0 ? <p>None.</p> : (
            <ul>
              {result.policy_passages.map((p) => (
                <li key={`${p.document}-${p.section}-${p.page_start}-${p.page_end}`}>
                  {p.document}, {p.page_start === p.page_end ? `p. ${p.page_start}` : `pp. ${p.page_start}-${p.page_end}`}, section {p.section}
                </li>
              ))}
            </ul>
          )}
        </Collapsible>
        {application && (
          <Collapsible title="Applicant details" note={`${rm(application.loan_amount_rm)} over ${application.loan_duration_months} months`}>
            <dl className="profile">
              <Figure label="Loan amount" value={rm(application.loan_amount_rm)} />
              <Figure label="Tenure" value={`${application.loan_duration_months} months`} />
              <Figure label="Interest rate" value={`${application.interest_rate_percent}% a year`} />
              {affordability && <Figure label="Monthly income" value={rm(affordability.total_income_rm)} />}
              {PROFILE.filter(([name]) => application[name]).map(([name, label]) => (
                <Figure key={name} label={label} value={readable(application[name])} />
              ))}
            </dl>
          </Collapsible>
        )}
        <Collapsible title="Agent trace" note={result.trace ? `${result.trace.length} steps` : 'Not saved'}>
          <p className="muted">Officer’s message: “{result.message}”</p>
          <Trace steps={result.trace} />
        </Collapsible>
      </section>

      <div className="next">
        <Link className="button" to="/assess">New assessment</Link>
        <Link to="/history">History</Link>
        <span className="muted">{result.created_at && `${when(result.created_at)} · `}Reference {id.slice(0, 8)}</span>
      </div>
    </>
  );
}
