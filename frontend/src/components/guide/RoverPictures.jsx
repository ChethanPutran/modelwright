// The drawings of the guided project "Rover rescue": a rover, its charging pad and the wind, and the tries it learns from.
const PAD = '#6FBF8E';
const BODY = '#D9DEF2';
const WIND = '#7F8DBB';
const MISS = '#E36A6A';
const DUST = '#2A2340';

const Rover = ({ x, y, turn = 0 }) => (
  <g transform={`translate(${x} ${y}) rotate(${turn})`}>
    <rect x={-16} y={-10} width={32} height={20} rx={5} fill={BODY} />
    <rect x={-6} y={-6} width={12} height={8} rx={2} fill="#5E9BF0" />
    {[-11, 11].map((cx) => <circle key={cx} cx={cx} cy={12} r={5} fill="#3D4C70" stroke={BODY} strokeWidth={1.5} />)}
    <line x1={10} y1={-10} x2={14} y2={-20} stroke={BODY} strokeWidth={2} />
    <circle cx={14} cy={-21} r={2.5} fill="#FFD678" />
  </g>
);

const Pad = ({ x, y }) => (
  <g transform={`translate(${x} ${y})`}>
    <ellipse rx={30} ry={11} fill="none" stroke={PAD} strokeWidth={3} />
    <path d="M3 -9 L-6 2 H1 L-3 10 L7 -1 H0 Z" fill={PAD} />
  </g>
);

const Gusts = ({ y0 }) => [0, 1, 2].map((i) => (
  <path key={i} className="twinkle" d={`M${170 + i * 26} ${y0 + i * 30} q14 -8 28 0 t28 0`} fill="none" stroke={WIND} strokeWidth={2} strokeLinecap="round" />
));

export function RoverTarget() {
  return (
    <>
      <rect x={0} y={150} width={480} height={50} fill={DUST} />
      <Gusts y0={60} />
      <Rover x={80} y={160} />
      <Pad x={400} y={168} />
      <text x={400} y={140} fill="#A9B2D6" fontSize={12} textAnchor="middle">charging pad</text>
    </>
  );
}

// Each try is a path from the start; the reward it earned is written at its end.
const TRIES = [
  { d: 'M60 170 C120 160 150 90 190 60', end: [190, 60], reward: '-2.0', hit: false },
  { d: 'M60 170 C140 170 210 150 250 110', end: [250, 110], reward: '+1.4', hit: false },
  { d: 'M60 170 C160 175 300 175 400 168', end: [400, 168], reward: '+9.2', hit: true },
];

export function TrialAndError() {
  return (
    <>
      <rect x={0} y={150} width={480} height={50} fill={DUST} />
      <Pad x={400} y={168} />
      {TRIES.map(({ d, end: [x, y], reward, hit }) => (
        <g key={d}>
          <path d={d} fill="none" stroke={hit ? PAD : MISS} strokeWidth={2.5} strokeDasharray="6 5" />
          <text x={x + (hit ? -6 : 12)} y={y - 14} fill={hit ? PAD : MISS} fontSize={13} fontWeight={600} textAnchor={hit ? 'end' : 'start'}>{reward}</text>
        </g>
      ))}
      <Rover x={60} y={170} />
    </>
  );
}
