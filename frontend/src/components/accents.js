// The accent colour. White text needs a contrast of 4.5:1 on it, and it needs 4.5:1 on the page where it is a link
// (WCAG 2.1 AA). One blue does both in light mode; in dark mode the blue that reads as text is too light under white
// text, so filled surfaces have their own (`fill`, `fillHover`). Checked by tests/accents.test.mjs (ISS-0674).
export const accents = {
  light: { main: '#006EDB', hover: '#0063D1', fill: '#006EDB', fillHover: '#005BBF' },
  dark: { main: '#0A84FF', hover: '#409CFF', fill: '#006EDB', fillHover: '#005BBF' },
};

/** Avatar and cursor fills that carry white initials, in both modes. */
export const PEOPLE = { blue: '#006EDB', purple: '#8E44AD', orange: '#B85C00', green: '#1E7B34', red: '#C41E1E', navy: '#0058B8' };

const DARK_TEXT = '#1D1D1F';
/** Text on a status colour: the dark mode's status colours are bright, so they carry dark text. */
export const onStatus = (mode) => (mode === 'light' ? '#FFFFFF' : DARK_TEXT);

const luminance = (hex) => {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** The WCAG contrast ratio of two `#RRGGBB` colours. */
export const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

/** White or dark text, whichever reads on a fill the platform does not choose (a provider's brand colour). */
export const textOn = (hex) => (!/^#[0-9a-f]{6}$/i.test(hex) || contrast('#FFFFFF', hex) >= 4.5 ? '#FFFFFF' : DARK_TEXT);
