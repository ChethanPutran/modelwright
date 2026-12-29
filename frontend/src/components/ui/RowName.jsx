// The name in a table row that opens something: a real link (`to`) or, for a row that selects, a button (`onClick`), so
// the keyboard and a screen reader can open the row. The click on the rest of the row stays as a shortcut for the mouse.
import { Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';

const LOOK = {
  // On a phone the table scrolls sideways, so a name need not wrap at every word.
  display: { xs: 'inline-block', sm: 'inline' }, minWidth: { xs: 110, sm: 0 },
  color: 'inherit', font: 'inherit', textAlign: 'left', verticalAlign: 'baseline',
  '&:focus-visible': { outline: 2, outlineStyle: 'solid', outlineColor: 'primary.main', outlineOffset: 2, borderRadius: '3px' },
};

export default function RowName({ to, onClick, children, ...rest }) {
  const stop = (e) => { e.stopPropagation(); onClick?.(e); };
  const as = to ? { component: RouterLink, to } : { component: 'button', type: 'button' };
  return <Link {...as} underline="hover" sx={LOOK} onClick={stop} {...rest}>{children}</Link>;
}
