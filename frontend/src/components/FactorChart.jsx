import { readable } from '../format.js';
import { slideIn } from '../slideIn.js';

/** SHAP contributions as bars around a centre line: left lowers the risk, right raises it. */
export default function FactorChart({ factors }) {
  const largest = Math.max(...factors.map((factor) => Math.abs(factor.contribution)));
  return (
    <ul className="factors" ref={slideIn}>
      {factors.map((factor) => {
        const raises = factor.contribution > 0;
        return (
          <li key={factor.feature}>
            <span className="factor-name">{factor.label} <strong>{readable(factor.value)}</strong></span>
            <span className="factor-effect">{raises ? '▲' : '▼'} {factor.effect} <span title="Contribution in log-odds">{raises ? '+' : ''}{factor.contribution.toFixed(3)}</span></span>
            <span className="factor-track" aria-hidden="true">
              <i data-grow className={raises ? 'raises' : 'lowers'} style={{ width: `${(Math.abs(factor.contribution) / largest) * 50}%` }} />
            </span>
          </li>
        );
      })}
    </ul>
  );
}
