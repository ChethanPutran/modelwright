// The drawings of the guided project "Lights out": a power grid with a broken place, and news that travels along it.
const LIT = '#FFD678';
const DARK = '#3D4C70';
const BROKEN = '#E36A6A';
const LINE = '#7F8DBB';
const PLACES = [[70, 100, 'plant'], [158, 56, 'lit'], [168, 146, 'lit'], [250, 96, 'broken'], [330, 50, 'dark'], [338, 140, 'dark'], [418, 92, 'dark'], [254, 168, 'lit']];
const LINES = [[0, 1], [0, 2], [1, 3], [3, 4], [3, 5], [4, 6], [2, 7]];

const House = ({ x, y, kind }) => (
  <g transform={`translate(${x} ${y})`}>
    <path d="M-17 -4 L0 -20 L17 -4 V17 H-17 Z" fill={kind === 'broken' ? '#5A3340' : '#24305A'} stroke={kind === 'broken' ? BROKEN : LINE} strokeWidth={2} />
    {[-10, 3].map((left) => <rect key={left} x={left} y={0} width={7} height={9} fill={kind === 'lit' ? LIT : '#10162E'} />)}
    {kind === 'broken' && <path d="M-11 -11 L11 13 M11 -11 L-11 13" stroke={BROKEN} strokeWidth={4} strokeLinecap="round" />}
  </g>
);

const Plant = ({ x, y }) => (
  <g transform={`translate(${x} ${y})`}>
    <circle r={25} fill={LIT} />
    <path d="M4 -16 L-9 3 H0 L-4 16 L9 -3 H0 Z" fill="#8A5A00" />
  </g>
);

export function PowerGrid() {
  return (
    <>
      {LINES.map(([a, b]) => {
        const live = a < 3 && b !== 3;
        return <line key={`${a}-${b}`} x1={PLACES[a][0]} y1={PLACES[a][1]} x2={PLACES[b][0]} y2={PLACES[b][1]} stroke={live ? LIT : DARK} strokeWidth={4} />;
      })}
      {PLACES.map(([x, y, kind]) => (kind === 'plant' ? <Plant key={x} x={x} y={y} /> : <House key={`${x}-${y}`} x={x} y={y} kind={kind} />))}
    </>
  );
}

const HEARD = ['', 'after 1 round', 'after 2 rounds', 'after 3 rounds', 'not yet'];

export function Messages() {
  return (
    <>
      <line x1={56} y1={88} x2={424} y2={88} stroke={DARK} strokeWidth={4} />
      <line x1={56} y1={88} x2={332} y2={88} stroke={LIT} strokeWidth={4} />
      {[0, 1, 2].map((i) => <path key={i} d={`M${98 + i * 92} 62 q10 -14 20 0 m-1 -9 l1 9 l-9 0`} fill="none" stroke="#fff" strokeWidth={2.5} strokeLinecap="round" />)}
      {HEARD.map((label, i) => {
        const x = 56 + i * 92;
        return (
          <g key={x}>
            {i === 0 ? <Plant x={x} y={88} /> : <House x={x} y={88} kind={i < 4 ? 'lit' : 'dark'} />}
            <text x={x} y={136} fill="#A9B2D6" fontSize={12} textAnchor="middle">{label}</text>
          </g>
        );
      })}
    </>
  );
}
