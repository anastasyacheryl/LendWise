import { Link } from 'react-router-dom';
import Icon from '../components/Icon.jsx';
import { slideIn } from '../slideIn.js';

const STEPS = [
  { icon: 'risk', title: 'Risk model', by: 'Machine learning',
    text: 'A model trained on past loans estimates how likely the borrower is to default within 12 months, and shows which factors moved the estimate.' },
  { icon: 'calculator', title: 'Affordability', by: 'Calculation',
    text: 'The monthly instalment, the debt service ratio and the income left after repayments are worked out from the form.' },
  { icon: 'book', title: 'Policy search', by: 'Document search',
    text: 'During an assessment, the AI agent searches three Bank Negara Malaysia (BNM) documents for related passages. They are supporting reference and do not set the outcome. Policy chat searches the same documents to answer questions.' },
  { icon: 'rules', title: 'Decision rules', by: 'Fixed rules',
    text: 'Fixed rules compare the results with set limits. The most severe result becomes the outcome: approve, review or reject. Each rule in the result is labelled “BNM” or “Assumption”.' },
  { icon: 'spark', title: 'Explanation', by: 'Written by AI',
    text: 'The AI agent explains the outcome in plain language and lists what to check. It cannot change the outcome.' },
  { icon: 'person', title: 'Your decision', by: 'Loan officer',
    text: 'You read the reasons, check the documents and make the final decision.' },
];

const TERMS = [
  ['PD', 'Probability of default', 'The estimated chance that the borrower defaults within 12 months. A PD of 20% means that about 20 of 100 similar loans are expected to default.'],
  ['DSR', 'Debt service ratio', 'The share of monthly income that goes to loan repayments, including the new loan. Lower is easier to afford.'],
  ['SHAP', 'Risk factors', 'A method that shows how much each detail raised or lowered the PD. It shows association, not cause.'],
  ['BNM', 'Bank Negara Malaysia', 'The central bank of Malaysia. Its policy documents are the source for Policy chat and for rules labelled “BNM”.'],
];

export default function HowItWorks() {
  return (
    <>
      <div className="page-head">
        <h1>How LendWise works, <em>step by step</em></h1>
        <p>LendWise helps Malaysian loan officers judge how risky a personal loan is, and shows the reasons behind every recommendation.</p>
      </div>

      <section className="section">
        <h2>From application to decision</h2>
        <ol className="flow">
          {STEPS.map((step, index) => (
            <li key={step.title} ref={slideIn}>
              <span className="icon-tile"><Icon name={step.icon} /></span>
              <div>
                <h3>{index + 1}. {step.title} <small>{step.by}</small></h3>
                <p>{step.text}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="section">
        <h2>What the outcomes mean</h2>
        <dl className="definitions">
          <div><dt><span className="outcome approve">approve</span></dt><dd>Every rule is met.</dd></div>
          <div><dt><span className="outcome review">review</span></dt><dd>At least one rule needs a closer look by the officer.</dd></div>
          <div><dt><span className="outcome reject">reject</span></dt><dd>At least one rule is clearly not met.</dd></div>
        </dl>
      </section>

      <section className="section">
        <h2>Terms used in the app</h2>
        <dl className="definitions">
          {TERMS.map(([short, name, text]) => (
            <div key={short} ref={slideIn}><dt>{short}<small>{name}</small></dt><dd>{text}</dd></div>
          ))}
        </dl>
      </section>

      <Link className="button" to="/assess">Start assessment</Link>
    </>
  );
}
