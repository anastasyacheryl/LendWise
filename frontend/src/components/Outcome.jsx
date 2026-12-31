export default function Outcome({ value, large = false }) {
  const outcome = value ?? 'none';
  return <span className={`outcome ${outcome} ${large ? 'large' : ''}`}>{value ?? 'no result'}</span>;
}
