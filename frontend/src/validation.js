const number = (value) => Number(value).toLocaleString('en-MY');

/** A short message from the limits set on a form control. Empty if the value is fine. */
export function messageFor({ validity, min, max, tagName }) {
  if (validity.badInput) return 'Enter a number.';
  if (validity.valueMissing) return tagName === 'SELECT' ? 'Choose an option.' : 'Fill in this field.';
  if (validity.rangeUnderflow) return `Enter ${number(min)} or more.`;
  if (validity.rangeOverflow) return `Enter ${number(max)} or less.`;
  if (validity.stepMismatch) return 'Enter a whole number.';
  return validity.valid ? '' : 'Check this value.';
}

/** Messages by field name for the whole form. */
export function findErrors(formElement, values) {
  const errors = {};
  for (const control of formElement.elements) {
    const message = control.name in values && messageFor(control);
    if (message) errors[control.name] = message;
  }
  // The server refuses an application without any income.
  const income = Object.keys(values).filter((name) => name.startsWith('income_')).reduce((sum, name) => sum + Number(values[name]), 0);
  if (!errors.income_salary_rm && income <= 0) errors.income_salary_rm = 'Enter a salary above 0, or add other income.';
  return errors;
}
