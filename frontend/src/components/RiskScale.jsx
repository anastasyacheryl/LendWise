import { percent } from '../format.js';
import Strands from './Strands.jsx';

const limit = (value) => `${Number((value * 100).toFixed(1))}%`;

function inPlainWords(risk) {
  const loans = Math.round(risk * 100);
  if (loans > 99) return 'More than 99 in 100 similar loans are expected to default within 12 months.';
  if (loans < 1) return 'Fewer than 1 in 100 similar loans is expected to default within 12 months.';
  return `The model estimates that about ${loans} in 100 similar loans ${loans === 1 ? 'defaults' : 'default'} within 12 months.`;
}

/** The default risk on a scale with the model's own limits. The lines above it end at the real position. */
export default function RiskScale({ prediction }) {
  const { probability_of_default: risk, model } = prediction;
  const { approve_below: review, reject_at_or_above: reject } = model.thresholds;
  const max = Math.min(1, Math.max(0.6, Math.ceil(risk * 10) / 10));
  const current = risk < review ? 'approve' : risk < reject ? 'review' : 'reject';
  const zone = (name) => (name === current ? `${name} current` : name);
  const at = (value) => `${(value / max) * 100}%`;
  return (
    <section className="risk" style={{ '--at': at(risk) }} aria-label="Default risk">
      <Strands from="top" target={Math.min(0.97, Math.max(0.03, risk / max))} />
      <p className="risk-value"><strong>{percent(risk)}</strong> default risk (PD)</p>
      <div className="scale" aria-hidden="true">
        <span className={zone('approve')} style={{ width: at(review) }} />
        <span className={zone('review')} style={{ width: at(reject - review) }} />
        <span className={zone('reject')} style={{ width: at(max - reject) }} />
        <i />
      </div>
      <ul className="scale-labels" aria-label="Limits for the default risk">
        <li style={{ width: at(review) }}>Approve <span>below {limit(review)}</span></li>
        <li style={{ width: at(reject - review) }}>Review</li>
        <li style={{ width: at(max - reject) }}>Reject <span>from {limit(reject)}</span></li>
      </ul>
      <p className="muted">{inPlainWords(risk)}</p>
    </section>
  );
}
