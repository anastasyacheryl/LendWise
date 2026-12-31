/** A closed section with its title and a short note. Opens with one click or with Enter. */
export default function Collapsible({ title, note, children }) {
  return (
    <details className="card collapsible">
      <summary><h2>{title}</h2>{note && <span>{note}</span>}</summary>
      <div>{children}</div>
    </details>
  );
}
