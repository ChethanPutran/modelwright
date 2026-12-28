// The drawings of the guided project "Storm watch": a storm on a radar screen, and a clip cut into cubes.
const LAYERS = [[1, '#287846'], [0.72, '#5ABE50'], [0.46, '#F0D246'], [0.22, '#E14632']];
const CELLS = [[-0.4, -0.2, 0.8], [0.35, 0.1, 1], [-0.1, 0.45, 0.7]];
const MUTED = '#A9B2D6';

const Storm = ({ x, y, size }) => LAYERS.map(([scale, colour]) => (
  <g key={colour} fill={colour}>
    {CELLS.map(([dx, dy, cell]) => <circle key={dx} cx={x + dx * size} cy={y + dy * size} r={size * cell * scale} />)}
  </g>
));

export function StormRadar() {
  return (
    <g transform="translate(240 100)">
      <circle r={90} fill="#10192C" stroke="#4E6A86" strokeWidth={2} />
      <path d="M0 0 L84 -32 A90 90 0 0 0 52 -73 Z" fill="#63C7A0" opacity={0.25} />
      <Storm x={-22} y={8} size={34} />
      <g fill="none" stroke="#7FA3BF" opacity={0.45}>
        <circle r={60} />
        <circle r={30} />
        <path d="M-90 0 H90 M0 -90 V90" />
      </g>
    </g>
  );
}

const SIZES = [15, 20, 26, 33];
const FRAME = 104;
const CUBE = 26;

export function ClipToCubes() {
  return (
    <>
      {SIZES.map((size, i) => (
        <g key={size} transform={`translate(${28 + i * 24} ${26 + i * 15})`}>
          <rect width={FRAME} height={FRAME} rx={4} fill="#10192C" stroke="#7FA3BF" />
          <Storm x={52} y={52} size={size * 0.8} />
        </g>
      ))}
      <path d="M226 100 h30 m-9 -8 l9 8 l-9 8" fill="none" stroke={MUTED} strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
      <g transform="translate(286 52)" stroke="#080A1C" strokeWidth={2}>
        {[0, 1, 2, 3].flatMap((row) => [0, 1, 2, 3].map((col) => {
          const [x, y] = [col * (CUBE + 9), row * (CUBE + 9)];
          const rain = [1, 2].includes(row) && [1, 2].includes(col);
          return (
            <g key={`${row}-${col}`} transform={`translate(${x} ${y})`}>
              <path d={`M0 0 l8 -8 h${CUBE} l-8 8 Z`} fill={rain ? '#F6E38A' : '#5B6E92'} />
              <path d={`M${CUBE} 0 l8 -8 v${CUBE} l-8 8 Z`} fill={rain ? '#B99A2C' : '#2A3654'} />
              <rect width={CUBE} height={CUBE} fill={rain ? '#F0D246' : '#3D4C70'} />
            </g>
          );
        }))}
      </g>
    </>
  );
}
