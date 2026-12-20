// Sorting the rows of the explorer's table view (client side, on the rows loaded).
const isBlank = (v) => v === null || v === undefined || v === '';

/** Compare two cells: numbers by value, anything else as text; blanks are handled by the caller. */
export function compareCells(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
}

/** The rows ordered by column `index` ('asc' | 'desc'); blank cells always last; `index` null keeps the order. */
export function sortRows(rows, index, direction = 'asc') {
  if (index === null || index === undefined) return rows;
  const sign = direction === 'desc' ? -1 : 1;
  return rows
    .map((row, position) => ({ row, position }))
    .sort((x, y) => {
      const a = x.row[index];
      const b = y.row[index];
      if (isBlank(a) || isBlank(b)) return isBlank(a) === isBlank(b) ? x.position - y.position : isBlank(a) ? 1 : -1;
      return sign * compareCells(a, b) || x.position - y.position;
    })
    .map((entry) => entry.row);
}
