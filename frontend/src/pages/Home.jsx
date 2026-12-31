import { Link } from 'react-router-dom';
import Steps from '../components/Steps.jsx';
import Strands from '../components/Strands.jsx';

export default function Home() {
  return (
    <div className="home">
      <section className="hero">
        <Strands from="left" target={0.5} moving />
        <svg className="star" viewBox="-22 -22 44 44" aria-hidden="true">
          <path d="M0-22C2.4-8 8-2.4 22 0 8 2.4 2.4 8 0 22-2.4 8-8 2.4-22 0-8-2.4-2.4-8 0-22z" />
        </svg>
        <h1>See the risk, <em>and the reasons behind it</em></h1>
        <p>LendWise helps loan officers assess personal loan applications and understand the reasons.</p>
        <div className="actions">
          <Link className="button" to="/assess">Start assessment</Link>
          <Link className="button secondary" to="/policy">Ask about BNM policy</Link>
        </div>
        <a className="see-steps" href="#steps">
          See the steps
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
            strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 5v14M6 13l6 6 6-6" /></svg>
        </a>
      </section>
      <Steps />
    </div>
  );
}
