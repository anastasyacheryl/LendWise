export default function Trace({ steps }) {
  if (!steps) return <p className="muted">The trace is missing: this assessment was saved before traces were stored.</p>;
  return (
    <ol className="trace">
      {steps.map((step) => (
        <li key={step.step}>
          <details>
            <summary>
              <code>{step.name}</code>
              <span className="muted">{step.kind === 'rules' ? 'Python rules' : `tool, ${step.duration_ms} ms`}</span>
              {!step.ok && <span className="tag failed">Failed</span>}
            </summary>
            <h4>Input</h4>
            <pre>{JSON.stringify(step.input, null, 2)}</pre>
            <h4>Output</h4>
            <pre>{JSON.stringify(step.output, null, 2)}</pre>
          </details>
        </li>
      ))}
    </ol>
  );
}
