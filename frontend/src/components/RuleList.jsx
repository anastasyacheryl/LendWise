import { readable } from '../format.js';

const RESULTS = { approve: 'Met', review: 'Review', reject: 'Reject' };

export function Basis({ check }) {
  return <span className={`tag ${check.is_assumption ? 'assumption' : 'bnm'}`}>{check.is_assumption ? 'Assumption' : 'BNM'}</span>;
}

export default function RuleList({ checks }) {
  return (
    <ul className="rules">
      {checks.map((check) => (
        <li key={check.rule}>
          <span className={`outcome ${check.result}`}>{RESULTS[check.result]}</span>
          <div className="rule-name">
            <h3>{check.rule}</h3>
            <small>{check.source.replace(/^Assumption: /, '')}</small>
          </div>
          <div className="rule-value">
            <strong>{readable(check.value)}</strong>
            <small>Limit: {check.limit}</small>
          </div>
          <Basis check={check} />
        </li>
      ))}
    </ul>
  );
}
