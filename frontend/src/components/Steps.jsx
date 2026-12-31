import Icon from './Icon.jsx';

const STAR = 'M0-22C2.4-8 8-2.4 22 0 8 2.4 2.4 8 0 22-2.4 8-8 2.4-22 0-8-2.4-2.4-8 0-22z';
const INPUTS = ['Loan', 'Income', 'Debts', 'Profile'];
const CHECKS = ['risk', 'calculator', 'rules'];
const STRANDS = [-1, 0, 1];

// Each panel stands 32px lower than the one before it, so lines that leave at 116 arrive at 84.
const LEAVE = 116;
const ARRIVE = 84;

/** Lines that are drawn as the page scrolls. After that, a light runs along each of them. */
function Lines({ paths }) {
  return paths.map((path, index) => (
    <g key={index}>
      {STRANDS.map((strand) => <path key={strand} className="thread" pathLength="1" d={path(strand)} />)}
      <g className="light">
        <path className="pulse" pathLength="100" d={path(0)} style={{ animationDelay: `${index * -2.7}s` }} />
      </g>
    </g>
  ));
}

function Inputs() {
  const y = (index) => 31 + index * 44;
  return (
    <>
      <Lines paths={INPUTS.map((_, index) => (strand) => (
        `M100 ${y(index) + strand * 5} C230 ${y(index) + strand * 5} 240 ${LEAVE + strand * 2} 376 ${LEAVE + strand * 2}`
      ))} />
      {INPUTS.map((label, index) => (
        <g key={label}>
          <rect x="24" y={y(index) - 16} width="92" height="32" rx="16" />
          <text x="70" y={y(index) + 5} textAnchor="middle">{label}</text>
        </g>
      ))}
    </>
  );
}

function Checks() {
  const y = (index) => 36 + index * 64;
  return (
    <>
      <Lines paths={CHECKS.map((_, index) => (strand) => (
        `M-8 ${ARRIVE + strand * 2} C90 ${ARRIVE + strand * 2} 80 ${y(index) + strand * 5} 184 ${y(index) + strand * 5}`
        + ` S280 ${LEAVE + strand * 2} 376 ${LEAVE + strand * 2}`
      ))} />
      {CHECKS.map((name, index) => (
        <g key={name} transform={`translate(184 ${y(index)})`}>
          <circle r="25" />
          <g transform="translate(-13 -13)"><Icon name={name} size={26} /></g>
        </g>
      ))}
    </>
  );
}

function Decision() {
  return (
    <>
      <Lines paths={[(strand) => `M-8 ${ARRIVE + strand * 2} C60 ${ARRIVE + strand * 2} 60 100 116 100 C160 ${100 + strand * 22} 190 ${100 + strand * 22} 250 100`]} />
      <path className="spark" d={STAR} transform="translate(116 100) scale(1.35)" />
      <g transform="translate(264 100)">
        <circle r="46" />
        <g transform="translate(-24 -25)"><Icon name="person" size={48} /></g>
      </g>
    </>
  );
}

const STEPS = [
  ['Enter the application', 'Loan, income, debts and applicant profile.', Inputs],
  ['LendWise checks it', 'Risk estimate, affordability and relevant rules.', Checks],
  ['Make the final decision', 'Review the reasons, then decide.', Decision],
];

/** Three panels that together show one picture: the details come in, are checked, and reach the loan officer. */
export default function Steps() {
  return (
    <section className="steps" id="steps">
      <h2>Three steps to a decision</h2>
      <ol>
        {STEPS.map(([title, text, Art]) => (
          <li key={title}>
            <svg className="art" viewBox="0 0 368 200" fill="none" aria-hidden="true"><Art /></svg>
            <div><strong>{title}</strong>{text}</div>
          </li>
        ))}
      </ol>
    </section>
  );
}
