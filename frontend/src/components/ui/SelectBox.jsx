// The one look of a native select (28 px high, or 24 px with `dense` in a narrow inspector): a native list keeps long
// option lists quick and works on a phone. Takes <option> children and every select attribute.
import { Box } from '@mui/material';

// A grey caret that reads on both papers, in place of each browser's own.
const CARET = `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='8' height='5'%3E%3Cpath d='M0 0h8L4 5z' fill='%238E8E93'/%3E%3C/svg%3E")`;

export default function SelectBox({ dense = false, sx, children, ...rest }) {
  return (
    <Box
      component="select"
      sx={{
        height: dense ? 24 : 28, minWidth: 0, maxWidth: '100%', boxSizing: 'border-box', border: 1, borderColor: 'line.frame',
        borderRadius: '5px', font: 'inherit', fontSize: 12, color: 'text.primary', bgcolor: 'background.paper',
        appearance: 'none', p: '0 22px 0 8px', textOverflow: 'ellipsis', cursor: 'pointer',
        backgroundImage: CARET, backgroundRepeat: 'no-repeat', backgroundPosition: 'right 8px center',
        '&:disabled': { opacity: 0.55, cursor: 'default' },
        '&:focus-visible': { outline: 2, outlineStyle: 'solid', outlineColor: 'primary.main', outlineOffset: 1 },
        ...sx,
      }}
      {...rest}
    >
      {children}
    </Box>
  );
}
