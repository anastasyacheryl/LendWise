const WIDTH = 292;
const HEIGHT = 132;
const POINT = { x: 246, y: HEIGHT / 2 };

/** One line for each required detail. A line lights up when its field is filled in. */
export default function IntakePanel({ fields, form }) {
  const missing = fields.filter((field) => form[field.name] === '');
  const filled = fields.length - missing.length;
  return (
    <>
      <svg className="intake" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} fill="none" aria-hidden="true">
        {fields.map((field, index) => {
          const y = 6 + (index * (HEIGHT - 12)) / (fields.length - 1);
          const line = `M0 ${y} C${WIDTH * 0.42} ${y} ${WIDTH * 0.45} ${POINT.y} ${POINT.x} ${POINT.y}`;
          return <path key={field.name} className={form[field.name] === '' ? '' : 'lit'} d={line} />;
        })}
        <path className={missing.length ? 'spark' : 'spark ready'} transform={`translate(${POINT.x} ${POINT.y})`}
          d="M0-22C2.4-8 8-2.4 22 0 8 2.4 2.4 8 0 22-2.4 8-8 2.4-22 0-8-2.4-2.4-8 0-22z" />
      </svg>
      <p className="intake-count"><strong>{filled} of {fields.length}</strong> required details</p>
      <p className="intake-missing">
        {missing.length ? `Still needed: ${missing.map((field) => field.label.toLowerCase()).join(', ')}.` : 'Everything needed is filled in.'}
      </p>
    </>
  );
}
