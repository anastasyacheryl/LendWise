import LABELS from './labels.json';

// Names and limits follow LoanApplication in backend/app/schemas.py. Labels are shown, values are sent.
const money = (name, label, extra = {}) => ({ name, label, unit: 'RM', min: 0, step: 'any', ...extra });
const count = (name, label, extra = {}) => ({ name, label, min: 0, max: 100, step: 1, ...extra });
const choice = (name, label, values) => ({
  name, label, required: true, options: values.map((value) => [value, LABELS[name][value]]),
});

export const LOAN = [
  money('loan_amount_rm', 'Loan amount', { required: true, min: 1, max: 1000000 }),
  { name: 'loan_duration_months', label: 'Tenure', unit: 'months', hint: 'At most 120', min: 1, max: 120, step: 1, required: true },
  { name: 'interest_rate_percent', label: 'Interest rate', unit: '% a year', min: 0.01, max: 100, step: 'any', required: true },
];

export const SALARY = [money('income_salary_rm', 'Salary', { required: true })];

export const OTHER_INCOME = [
  money('income_pension_rm', 'Pension'),
  money('income_family_allowance_rm', 'Family allowance'),
  money('income_social_welfare_rm', 'Social welfare'),
  money('income_leave_pay_rm', 'Leave pay'),
  money('income_child_support_rm', 'Child support'),
  money('income_other_rm', 'Other income'),
];

export const DEBTS = [
  money('monthly_liabilities_rm', 'Existing monthly repayments'),
  count('existing_liabilities_count', 'Number of debts'),
];

export const ADVANCED = [
  money('monthly_payment_rm', 'Monthly instalment', { hint: 'Leave empty to calculate it' }),
  count('refinance_liabilities_count', 'Debts this loan refinances'),
];

export const HISTORY = [
  count('previous_loans_count', 'Previous loans'),
  money('previous_loans_amount_rm', 'Amount of previous loans'),
  money('previous_repayments_rm', 'Amount repaid'),
  count('previous_early_repayments_count', 'Early repayments'),
];

// Renting, "1 to 3 years" and "3 to 5 years" each combine two training categories. The more common one is sent.
export const PROFILE = [
  choice('education', 'Education', ['primary', 'basic', 'secondary', 'vocational', 'higher']),
  choice('home_ownership', 'Living situation', ['owner', 'mortgage', 'tenant_furnished', 'living_with_parents', 'other']),
  choice('verification_type', 'Income check', [
    'income_unverified', 'income_unverified_phone_checked', 'income_verified', 'income_and_expenses_verified']),
  choice('employment_duration', 'Time in current job', [
    'UpTo1Year', 'UpTo2Years', 'UpTo5Years', 'MoreThan5Years', 'Retiree', 'Other']),
];

const FIELDS = [...LOAN, ...SALARY, ...OTHER_INCOME, ...DEBTS, ...ADVANCED, ...HISTORY, ...PROFILE];

export const REQUIRED = FIELDS.filter((field) => field.required);

export const DEFAULT_MESSAGE = 'Please assess this application and explain the result.';

// The what-if question is optional. The agent always gets the standard request first.
export const toMessage = (whatIf) => [DEFAULT_MESSAGE, whatIf.trim()].filter(Boolean).join(' ');

export const EMPTY_FORM = Object.fromEntries(FIELDS.map((field) => [field.name, '']));

export const toForm = (application) => ({
  ...EMPTY_FORM,
  ...Object.fromEntries(Object.entries(application).map(([name, value]) => [name, String(value)])),
});

// Empty fields are left out, so the backend applies its defaults.
export const toApplication = (form) =>
  Object.fromEntries(
    FIELDS.filter((field) => form[field.name] !== '').map((field) => [
      field.name, field.options ? form[field.name] : Number(form[field.name]),
    ]),
  );

export const filledCount = (form, fields) => fields.filter((field) => form[field.name] !== '').length;
