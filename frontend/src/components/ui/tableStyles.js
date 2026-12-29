// The designs' plain tables inside a card: no header tint, 6 px × 8 px head cells, 7 px × 8 px body cells.
export const COMPACT_TABLE_SX = {
  '& th': { bgcolor: 'transparent', p: '6px 8px', borderBottomColor: 'divider', lineHeight: 'normal' },
  '& td': { p: '7px 8px', borderBottomColor: 'gridline', fontVariantNumeric: 'tabular-nums', lineHeight: 'normal' },
};

// A table drawn as a grid of rows (not a <Table>): columns keep `minWidth` px in total, and a narrower card scrolls
// sideways instead of squeezing them.
export const scrollRowsSx = (minWidth) => ({ overflowX: 'auto', overflowY: 'hidden', '& > *': { minWidth } });

// A list screen's table with no icon button in its rows (Recipes rows end with one, 32 px high): rows are as tall as
// Recipes rows so every list reads the same.
export const LIST_TABLE_SX = { '& tbody td': { height: 51, boxSizing: 'border-box' } };

// The body of a panel that holds a list table edge to edge: no space under the last row, and no line under it, so the
// row meets the box boundary.
export const LIST_PANEL_BODY_SX = { px: 0, pb: 0, '& tbody tr:last-child td': { borderBottom: 0 } };
