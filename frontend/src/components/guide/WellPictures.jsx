// The drawings of the guided project "Safe wells": wells that reach into different layers of the ground, of which the
// middle one holds arsenic, and the messy table a survey brings back.

const W = 480;
const H = 200;
const GROUND = 62;
const SAFE = '#7CC4F0';
const UNSAFE = '#F0836A';
const PAPER = '#E9ECF8';
const FAINT = '#6F7BB0';

const WELLS = [
  { x: 70, depth: 38 }, { x: 150, depth: 78 }, { x: 230, depth: 122 }, { x: 310, depth: 70 }, { x: 390, depth: 126 },
];
const LAYER = { top: 112, height: 46 }; // where the arsenic is
const DROPS = Array.from({ length: 26 }, (_, i) => ({ x: 14 + (i * 97) % 452, y: LAYER.top + 7 + (i * 29) % 33 }));

export function Wells() {
  return (
    <>
      <rect x={0} y={GROUND} width={W} height={H - GROUND} fill="#2B2438" />
      <rect x={0} y={LAYER.top} width={W} height={LAYER.height} fill={UNSAFE} opacity={0.2} />
      {DROPS.map((d) => <circle key={`${d.x}-${d.y}`} className="twinkle" style={{ animationDelay: `-${d.x % 4}s` }} cx={d.x} cy={d.y} r={1.8} fill={UNSAFE} />)}
      <text x={W - 12} y={LAYER.top + 14} fill={UNSAFE} fontSize={11} textAnchor="end">Arsenic</text>
      {WELLS.map(({ x, depth }) => {
        const end = GROUND + depth;
        const colour = end > LAYER.top && end < LAYER.top + LAYER.height ? UNSAFE : SAFE;
        return (
          <g key={x}>
            <line x1={x} y1={GROUND - 14} x2={x} y2={end} stroke={PAPER} strokeWidth={5} />
            <line x1={x} y1={GROUND - 14} x2={x} y2={end} stroke={colour} strokeWidth={2.5} />
            <circle cx={x} cy={end} r={5} fill={colour} />
            <path d={`M${x - 16} ${GROUND - 24} H${x + 8} V${GROUND - 12}`} fill="none" stroke={PAPER} strokeWidth={4} strokeLinecap="round" strokeLinejoin="round" />
            <path className="twinkle" d={`M${x + 8} ${GROUND - 9} c-4 6 -4 8 0 8 s4 -2 0 -8`} fill={colour} />
          </g>
        );
      })}
    </>
  );
}

const COLUMNS = [40, 140, 240, 340];
const ROWS = 6;
const GAPS = new Set(['1-2', '3-1', '4-3']); // row-column of a missing reading
const TWICE = [2, 5]; // the same well, entered twice

export function Survey() {
  return (
    <>
      <rect x={24} y={16} width={432} height={168} rx={8} fill="#141832" stroke={FAINT} />
      {COLUMNS.map((x) => <rect key={x} x={x} y={28} width={60} height={7} rx={3} fill={PAPER} />)}
      {Array.from({ length: ROWS }, (_, row) => {
        const y = 52 + row * 21;
        return (
          <g key={row}>
            {TWICE.includes(row) && <rect x={30} y={y - 6} width={420} height={18} rx={4} fill="#FFD678" opacity={0.18} />}
            {COLUMNS.map((x, column) => (GAPS.has(`${row}-${column}`)
              ? <text key={x} className="twinkle" x={x} y={y + 8} fill={UNSAFE} fontSize={14} fontWeight={700}>?</text>
              : <rect key={x} x={x} y={y} width={34 + ((TWICE.includes(row) ? 2 : row) * 13 + column * 17) % 40} height={6} rx={3} fill={FAINT} />))}
            <circle cx={436} cy={y + 3} r={5} fill={row % 2 ? UNSAFE : SAFE} />
          </g>
        );
      })}
    </>
  );
}
