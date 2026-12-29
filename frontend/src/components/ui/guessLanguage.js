// The language of a text when the caller does not name it: json, python, yaml or plain.
export const PLAIN = 'plain';

export function guessLanguage(text) {
  const t = String(text || '').trimStart();
  if (/^[{[]/.test(t)) return 'json';
  if (/^(import|from)\s+\S+|^\s*(def|class)\s+\w+/m.test(t)) return 'python';
  if (/^[\w"'-]+:(\s|$)/m.test(t) && !/[;{}]\s*$/m.test(t)) return 'yaml';
  return PLAIN;
}
