// The designs' compact controls (admin screens). Table: 12 px text, 6 px 8 px head cells on white, 7 px 8 px body
// cells. Input (.inp): 26 px high, 12 px text, 5 px corners. Field label (.sec): 11 px semibold grey above a control.
export const compactTableSx = {
  '& .MuiTableCell-root': { p: '7px 8px', fontSize: 12 },
  '& .MuiTableCell-head': { p: '6px 8px', fontSize: 12, bgcolor: 'transparent' },
};

export const compactInputSx = {
  // The design's .inp: 26 px content box with a 1 px border (28 px), text 8 px inside the border.
  '& .MuiInputBase-root': { minHeight: 28, fontSize: 12, borderRadius: '5px' },
  '& .MuiInputBase-input, & .MuiSelect-select': { py: '5px', px: '9px', height: 'auto', lineHeight: 'normal' },
  '& .MuiOutlinedInput-notchedOutline': { borderColor: 'line.frame' },
  '& .MuiSelect-select': { pt: '6px', pb: '4px', pr: '24px !important' },
};

export const fieldLabelSx = { fontSize: 12, fontWeight: 600, color: 'text.secondary' };

// The shell pads the content 18 px 20 px; the admin designs pad it `top` px and `x` px. A page root with this style
// moves its content to the design's padding and lets text take the design's normal line height (MUI typography
// sets 1.43–1.66; an element that needs another line height sets it with !important).
export const designPageSx = (top = 14, x = 18) => ({
  mt: `${top - 18}px`,
  mx: `${x - 20}px`,
  lineHeight: 'normal',
  '& .MuiTypography-root, & .MuiTableCell-root, & .MuiInputBase-root, & .MuiToggleButton-root': { lineHeight: 'normal' },
});

// The designs' 24 px .btn (height: 24px; font-size: 12px), which the theme's 28 px button size does not cover.
export const smallButtonSx = { height: 24, minHeight: 24, fontSize: 12 };

// StatTile as the designs' .tile with flex sizing (10 px 12 px, 8 px corners, 2 px gaps, line-height normal).
export const designTileSx = {
  flex: '1 1 140px', p: '10px 12px', borderRadius: '8px', gap: '2px',
  '& .MuiTypography-root': { lineHeight: 'normal' },
};

// A screen drawn edge to edge under the toolbar (a canvas with its own panes): cancels the shell's 18 px 20 px padding
// and fills the window height below the toolbar (--page-height, set by Navigation).
export const fullBleedSx = {
  m: '-18px -20px', height: 'var(--page-height, calc(100dvh - 52px))', minHeight: 480, display: 'flex', lineHeight: 'normal',
};

// fullBleedSx for a screen of text and forms: under `lg` it is as tall as its content and the page scrolls, instead of
// panes that scroll inside a small window. Canvases and the log keep fullBleedSx.
export const flowingBleedSx = { ...fullBleedSx, height: { xs: 'auto', lg: fullBleedSx.height }, minHeight: { xs: 0, lg: fullBleedSx.minHeight } };

// The data and training designs' table inside a card: compactTableSx with grey semibold head text, light row rules
// (#F0F0F2) and normal line height. Spread into a <Table sx>.
export const cardTableSx = {
  '& .MuiTableCell-root': { ...compactTableSx['& .MuiTableCell-root'], lineHeight: 'normal' },
  '& .MuiTableCell-head': { ...compactTableSx['& .MuiTableCell-head'], fontWeight: 600, color: 'text.secondary', borderBottomColor: 'divider' },
  '& .MuiTableCell-body': { borderBottomColor: 'gridline' },
};

// A <Panel variant="card"> title at the design's normal line height (pass as headerSx).
export const cardHeadSx = { '& .MuiTypography-root': { lineHeight: 'normal' } };
