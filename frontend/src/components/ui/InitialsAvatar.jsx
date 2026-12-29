// A small (round or rounded-square) avatar with a person's initials; its colour follows the id, so a person keeps one colour everywhere.
// `initials` and `color` (optional) override both, e.g. with the server's presence colour of a co-editing session.
// `sx` (optional) adds styles, e.g. a ring.
import { Avatar } from '@mui/material';
import { PEOPLE } from '../accents.js';

const MUTED = '#636366';
const COLORS = [...Object.values(PEOPLE), MUTED];

const initials = (name, twoLetters) => {
  // `twoLetters`: names split on spaces only and a one-word name gives its first two letters ("Chethan" -> "CH",
  // "ci-bot" -> "CI"), as the admin designs show.
  const words = String(name || '?').split(twoLetters ? /\s+/ : /[\s._-]+/).filter(Boolean);
  if (twoLetters && words.length === 1) return words[0].slice(0, 2).toUpperCase();
  return words.slice(0, 2).map((w) => w[0].toUpperCase()).join('') || '?';
};

const colorOf = (key, colors = COLORS) => {
  let h = 0;
  for (const ch of String(key || '')) h = (h * 31 + ch.charCodeAt(0)) % 9973;
  return colors[h % colors.length];
};

export default function InitialsAvatar({ name, id, size = 24, muted = false, variant = 'circular', twoLetters = false, initials: given, color = null, fontSize, sx }) {
  return (
    <Avatar
      aria-hidden
      variant={variant}
      sx={{
        width: size, height: size, fontSize: fontSize ?? Math.round(size * 0.4), fontWeight: 700,
        bgcolor: muted ? MUTED : color || colorOf(id || name), color: 'common.white', ...sx,
      }}
    >
      {given || initials(name, twoLetters)}
    </Avatar>
  );
}
