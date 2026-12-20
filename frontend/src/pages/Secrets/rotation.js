// The rotation policy field's value: whole days, or empty for the project default.
export const MAX_ROTATION_DAYS = 3650;

/** The request value of the field: whole days from 1 to the maximum, or null for the project default. */
export const rotationDays = (text) => (/^\d+$/.test(String(text ?? '')) ? Number(text) : null);
export const rotationValid = (text) => {
  if (text === '' || text == null) return true;
  const days = rotationDays(text);
  return days !== null && days >= 1 && days <= MAX_ROTATION_DAYS;
};

/** "every day" / "every 45 days". */
export const policyText = (days) => (days === 1 ? 'every day' : `every ${days} days`);
