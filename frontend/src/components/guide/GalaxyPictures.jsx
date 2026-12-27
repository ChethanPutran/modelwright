// The drawings of the guided project "Galaxy painter": a field of galaxies, and noise that turns into one.
const SPIRAL = '#8FB4FF';
const GOLD = '#FFD08A';
const turnOf = (i) => (i * 67) % 180;

// Two arms and a bright middle, about 40 units wide.
function Spiral({ x, y, size = 1, turn = 0, opacity = 1 }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${size} ${size * 0.7})`} opacity={opacity}>
      <g fill="none" stroke={SPIRAL} strokeWidth={3} strokeLinecap="round">
        <path d="M0 -4 C14 -10 20 4 10 14 C2 21 -12 18 -20 8" />
        <path d="M0 4 C-14 10 -20 -4 -10 -14 C-2 -21 12 -18 20 -8" />
      </g>
      <circle r={5} fill={GOLD} />
    </g>
  );
}

function Elliptical({ x, y, size = 1, turn = 0 }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${size})`} fill={GOLD}>
      <ellipse rx={18} ry={11} opacity={0.2} />
      <ellipse rx={11} ry={7} opacity={0.4} />
      <ellipse rx={5} ry={3.5} />
    </g>
  );
}

export function Galaxies() {
  return Array.from({ length: 15 }, (_, i) => {
    const at = { x: 52 + (i % 5) * 94 + (i % 3) * 8 - 8, y: 38 + Math.floor(i / 5) * 62 + (i % 2) * 10 - 5 };
    const size = 0.7 + ((i * 5) % 7) / 10;
    return i % 3 === 1 ? <Elliptical key={i} {...at} size={size} turn={turnOf(i)} /> : <Spiral key={i} {...at} size={size} turn={turnOf(i)} />;
  });
}

const FRAME = 92;
const STAGES = 4;

export function NoiseToGalaxy() {
  return Array.from({ length: STAGES }, (_, stage) => {
    const left = 26 + stage * 112;
    const clear = stage / (STAGES - 1);
    return (
      <g key={stage} transform={`translate(${left} 54)`}>
        {Array.from({ length: 64 }, (__, i) => {
          const shade = Math.abs(Math.sin((i + 1) * 12.9898) * 43758.5453) % 1;
          return <rect key={i} x={(i % 8) * (FRAME / 8)} y={Math.floor(i / 8) * (FRAME / 8)} width={FRAME / 8} height={FRAME / 8} fill="#fff" opacity={shade * 0.8 * (1 - clear)} />;
        })}
        <Spiral x={FRAME / 2} y={FRAME / 2} size={1.8} turn={-20} opacity={clear} />
        <rect width={FRAME} height={FRAME} fill="none" stroke="#6F7BB0" />
        {stage < STAGES - 1 && <path d={`M${FRAME + 5} ${FRAME / 2} h9 m-4 -4 l4 4 l-4 4`} fill="none" stroke="#A9B2D6" strokeWidth={2} />}
      </g>
    );
  });
}
