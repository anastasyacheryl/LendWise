import { useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { runAgent } from '../api.js';
import ErrorMessage from '../components/ErrorMessage.jsx';
import Icon from '../components/Icon.jsx';
import IntakePanel from '../components/IntakePanel.jsx';
import examples from '../examples.json';
import {
  ADVANCED, DEBTS, EMPTY_FORM, HISTORY, LOAN, OTHER_INCOME, PROFILE, REQUIRED, SALARY, filledCount, toApplication, toForm, toMessage,
} from '../fields.js';
import { slideIn } from '../slideIn.js';
import { findErrors, messageFor } from '../validation.js';

function Field({ field, value, error, onChange, onLeave }) {
  const id = `field-${field.name}`;
  const described = [error && `${id}-error`, field.hint && `${id}-hint`].filter(Boolean).join(' ');
  const shared = {
    id, name: field.name, value, required: field.required,
    'aria-invalid': error ? true : undefined, 'aria-describedby': described || undefined,
    onChange: (e) => onChange(field.name, e.target.value), onBlur: (e) => onLeave(e.target),
  };
  return (
    <div className="field">
      <label htmlFor={id}>{field.label}{field.unit && <span className="visually-hidden"> ({field.unit})</span>}{field.required && <span aria-hidden="true"> *</span>}</label>
      {field.options ? (
        <select {...shared}>
          <option value="">Choose…</option>
          {field.options.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
      ) : (
        <div className={field.unit === 'RM' ? 'control money' : 'control'}>
          <input type="number" inputMode="decimal" min={field.min} max={field.max} step={field.step} {...shared} />
          {field.unit && <span className="unit" aria-hidden="true">{field.unit}</span>}
        </div>
      )}
      {error && <p className="field-error" id={`${id}-error`}><Icon name="alert" size={16} />{error}</p>}
      {field.hint && <small id={`${id}-hint`}>{field.hint}</small>}
    </div>
  );
}

function Fields({ fields, form, errors, onChange, onLeave }) {
  return (
    <div className="grid">
      {fields.map((field) => (
        <Field key={field.name} field={field} value={form[field.name]} error={errors[field.name]} onChange={onChange} onLeave={onLeave} />
      ))}
    </div>
  );
}

// Optional fields, closed at first. The number of filled-in fields stays visible when it is closed again.
function MoreFields({ title, open, onToggle, ...shared }) {
  const filled = filledCount(shared.form, shared.fields);
  return (
    <details className={title.startsWith('+') ? 'more add' : 'more'} open={open} onToggle={(e) => onToggle(e.currentTarget.open)}>
      <summary>{title}{filled > 0 && <span className="tag filled">{filled} filled in</span>}</summary>
      <Fields {...shared} />
    </details>
  );
}

export default function NewAssessment() {
  const [form, setForm] = useState(EMPTY_FORM);
  const [whatIf, setWhatIf] = useState('');
  const [open, setOpen] = useState({ income: false, advanced: false });
  const [borrowedBefore, setBorrowedBefore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [errors, setErrors] = useState({});
  const [showSamples, setShowSamples] = useState(false);
  const formElement = useRef(null);
  const navigate = useNavigate();

  const change = (name, value) => {
    setForm((current) => ({ ...current, [name]: value }));
    setErrors(({ [name]: fixed, ...others }) => others);
  };
  // A wrong value is reported when the officer leaves the field, an empty one only after submitting.
  const leave = (control) => {
    const message = !control.validity.valueMissing && messageFor(control);
    if (message) setErrors((current) => ({ ...current, [control.name]: message }));
  };
  const toggle = (section) => (isOpen) => setOpen((current) => ({ ...current, [section]: isOpen }));

  // Only fills in the form. Submitting stays a separate step.
  function loadExample(example) {
    const filled = toForm(example.application);
    setForm(filled);
    setWhatIf('');
    setOpen({ income: filledCount(filled, OTHER_INCOME) > 0, advanced: filledCount(filled, ADVANCED) > 0 });
    setBorrowedBefore(filledCount(filled, HISTORY) > 0);
    setError(null);
    setErrors({});
  }

  function answerHistory(answer) {
    setBorrowedBefore(answer);
    if (!answer) setForm((current) => ({ ...current, ...Object.fromEntries(HISTORY.map((field) => [field.name, ''])) }));
  }

  // Opens the section of the first wrong field and moves there.
  function showErrors(found) {
    setErrors(found);
    const first = [...formElement.current.elements].find((control) => control.name in found);
    const section = first?.closest('details');
    if (section) section.open = true;
    first?.focus();
  }

  async function submit(event) {
    event.preventDefault();
    if (loading) return;
    const found = findErrors(formElement.current, form);
    if (Object.keys(found).length > 0) {
      showErrors(found);
      return;
    }
    setErrors({});
    setLoading(true);
    setError(null);
    const application = toApplication(form);
    const message = toMessage(whatIf);
    try {
      const result = await runAgent(message, application);
      navigate(`/assessments/${result.assessment_id}`, { state: { result: { ...result, application, message } } });
    } catch (failure) {
      setError(failure);
      flushSync(() => setLoading(false));    // the fields must be enabled before one can get the focus
      if (Object.keys(failure.fields ?? {}).length > 0) showErrors(failure.fields);
    }
  }

  const shared = { form, errors, onChange: change, onLeave: leave };
  return (
    <form className="assess" ref={formElement} onSubmit={submit} aria-busy={loading} noValidate>
      <header className="form-head">
        <h1>New assessment</h1>
        <p>
          Fill in the {REQUIRED.length} required details.{' '}
          <button type="button" className="link" aria-expanded={showSamples} disabled={loading} onClick={() => setShowSamples(!showSamples)}>
            Try with sample data
          </button>
        </p>
        {showSamples && (
          <div className="examples" role="group" aria-label="Sample data">
            {examples.map((example) => (
              <button key={example.id} type="button" className="secondary" disabled={loading} onClick={() => loadExample(example)}>
                {example.label}
              </button>
            ))}
            <span>Fills the form with made-up data.</span>
          </div>
        )}
      </header>

      <fieldset className="plain sheet" disabled={loading}>
        <section ref={slideIn}>
          <h2>Loan</h2>
          <Fields fields={LOAN} {...shared} />
          <MoreFields title="Advanced options" fields={ADVANCED} {...shared}
            open={open.advanced} onToggle={toggle('advanced')} />
        </section>
        <section ref={slideIn}>
          <h2>Income and debts</h2>
          <p className="muted">Monthly amounts.</p>
          <Fields fields={[...SALARY, ...DEBTS]} {...shared} />
          <MoreFields title="+ Add other income" fields={OTHER_INCOME} {...shared}
            open={open.income} onToggle={toggle('income')} />
        </section>
        <section ref={slideIn}>
          <h2>Applicant profile</h2>
          <p className="muted">Choose the closest match.</p>
          <Fields fields={PROFILE} {...shared} />
          <fieldset className="plain question">
            <legend>Has the applicant borrowed from this lender before?</legend>
            {[[false, 'No'], [true, 'Yes']].map(([answer, label]) => (
              <label key={label}>
                <input type="radio" name="borrowed_before" checked={borrowedBefore === answer} onChange={() => answerHistory(answer)} />
                {label}
              </label>
            ))}
          </fieldset>
          {borrowedBefore && <Fields fields={HISTORY} {...shared} />}
        </section>
        <section ref={slideIn}>
          <h2>What-if question (optional)</h2>
          <label htmlFor="what-if">See how other loan terms change the result, for example “What if it were RM 10,000 over 24 months?”</label>
          <textarea id="what-if" rows="2" maxLength={1900} value={whatIf} onChange={(e) => setWhatIf(e.target.value)} />
        </section>
      </fieldset>

      <aside className="panel" aria-label="Assessment">
        <IntakePanel fields={REQUIRED} form={form} />
        <button type="submit" disabled={loading}>{loading ? 'Assessing…' : 'Assess application'}</button>
        {loading && <p className="panel-status" role="status"><span className="spinner" />This can take up to a minute.</p>}
        {Object.keys(errors).length > 0 && <p className="panel-status" role="alert">Check the marked fields.</p>}
        <ErrorMessage error={error}><p>Your entries are kept.</p></ErrorMessage>
      </aside>
    </form>
  );
}
