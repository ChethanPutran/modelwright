// The drawings of the guided project "Deep-sea film": jellyfish in dark water, and noise that turns into a clip.
const PINK = '#F078BE';
const BLUE = '#78C8FA';
const VIOLET = '#AA8CFA';
const WATER = ['#0A2C5C', '#030A22'];

/** One jellyfish; `squeeze` closes its bell (0 open, 1 closed). */
const Jellyfish = ({ x, y, size, colour, squeeze = 0, opacity = 1 }) => {
  const width = size * (1 - 0.38 * squeeze);
  const height = size * (0.8 + 0.35 * squeeze);
  return (
    <g transform={`translate(${x} ${y})`} opacity={opacity}>
      {[-0.75, -0.38, 0, 0.38, 0.75].map((side) => (
        <path key={side} d={`M${side * width} 0 q${size * 0.16} ${size * 0.4} 0 ${size * 0.75} t0 ${size * 0.7}`} fill="none" stroke={colour} strokeWidth={size * 0.09} strokeLinecap="round" opacity={0.65} />
      ))}
      <path d={`M${-width} 0 A${width} ${height} 0 0 1 ${width} 0 Z`} fill={colour} />
      <ellipse cx={-width * 0.35} cy={-height * 0.52} rx={width * 0.22} ry={height * 0.16} fill="#fff" opacity={0.6} />
    </g>
  );
};

const Water = ({ id, ...frame }) => (
  <>
    <defs>
      <linearGradient id={id} x2="0" y2="1"><stop stopColor={WATER[0]} /><stop offset="1" stopColor={WATER[1]} /></linearGradient>
    </defs>
    <rect {...frame} fill={`url(#${id})`} />
  </>
);

export function JellyfishAtSea() {
  return (
    <>
      <Water id="deep-sea" width={480} height={200} />
      {[[60, 150], [122, 40], [205, 170], [318, 60], [398, 164], [446, 34]].map(([x, y]) => <circle key={x} cx={x} cy={y} r={1.8} fill="#fff" opacity={0.35} />)}
      <Jellyfish x={116} y={118} size={26} colour={BLUE} squeeze={0.8} opacity={0.75} />
      <Jellyfish x={250} y={92} size={46} colour={PINK} />
      <Jellyfish x={382} y={112} size={30} colour={VIOLET} squeeze={0.4} opacity={0.85} />
    </>
  );
}

const SIDE = 58;
const CLIP = [0, 1, 0.3];  // how closed the bell is in each picture of the clip

function Strip({ y, clear, id }) {
  return CLIP.map((squeeze, n) => (
    <g key={n} transform={`translate(${n * (SIDE + 5)} ${y})`}>
      <Water id={`${id}-${n}`} width={SIDE} height={SIDE} />
      {clear && <Jellyfish x={SIDE / 2} y={34 - n * 4} size={15} colour={PINK} squeeze={squeeze} />}
      {!clear && Array.from({ length: 64 }, (_, i) => {
        const shade = Math.abs(Math.sin((i + 1 + n * 64) * 12.9898) * 43758.5453) % 1;
        return <rect key={i} x={(i % 8) * (SIDE / 8)} y={Math.floor(i / 8) * (SIDE / 8)} width={SIDE / 8} height={SIDE / 8} fill="#fff" opacity={shade * 0.8} />;
      })}
      <rect width={SIDE} height={SIDE} fill="none" stroke="#6F7BB0" />
    </g>
  ));
}

export function NoiseToFilm() {
  return (
    <>
      <g transform="translate(24 0)"><Strip y={71} id="noise" /></g>
      <path d="M224 100 h30 m-9 -8 l9 8 l-9 8" fill="none" stroke="#A9B2D6" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
      <g transform="translate(272 0)"><Strip y={71} clear id="film" /></g>
    </>
  );
}
