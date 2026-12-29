// The drawings of the guided project "Mystery metal": a metal plate with a warm spot under a heat camera, and the
// network that has to explain the readings and obey the law of heat at once.
const PLATE = '#5C6685';
const INK = '#A9B2D6';
const NODE = '#5E9BF0';
const FOUND = '#FFD678';
const HEAT = ['#7A4A6B', '#B4575F', '#E3815A', '#FFD678']; // from the edge of the warm spot to its middle

const WarmSpot = ({ x, y, size = 1 }) => HEAT.map((color, i) => (
  <circle key={color} cx={x} cy={y} r={(44 - i * 11) * size} fill={color} />
));

// What the camera makes of the plate: the same spot in coarse squares, some of them wrong.
const Reading = ({ x, y, cells = 9, cell = 14 }) => Array.from({ length: cells * cells }, (_, i) => {
  const [column, row] = [i % cells, Math.floor(i / cells)];
  const noise = Math.sin(i * 12.9898) * 43758.5453;
  const away = Math.hypot(column - 3, row - 5) + (noise - Math.floor(noise) - 0.5) * 1.6;
  const level = Math.max(-1, Math.min(3, Math.floor(3.6 - away)));
  return <rect key={i} x={x + column * cell} y={y + row * cell} width={cell} height={cell} fill={level < 0 ? '#2A2F4F' : HEAT[level]} />;
});

export function HotPlate() {
  return (
    <>
      <rect x={50} y={52} width={170} height={126} rx={6} fill={PLATE} />
      <WarmSpot x={110} y={122} />
      <rect x={118} y={6} width={40} height={20} rx={4} fill="#3D4C70" />
      <path d="M126 26 L70 52 M150 26 L206 52" stroke={INK} strokeWidth={1.5} strokeDasharray="5 5" />
      <text x={168} y={20} fill={INK} fontSize={11}>heat camera</text>
      <path d="M236 115 h40 m-9 -7 l9 7 l-9 7" fill="none" stroke={INK} strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" />
      <Reading x={296} y={52} />
      <text x={135} y={194} fill={INK} fontSize={12} textAnchor="middle">which metal?</text>
      <text x={359} y={194} fill={INK} fontSize={12} textAnchor="middle">what we see</text>
    </>
  );
}

const LAYERS = [[190, [70, 130]], [235, [45, 85, 125, 165]], [280, [70, 130]]];

export function NetworkAndLaw() {
  return (
    <>
      <Reading x={24} y={14} cell={8} />
      <text x={60} y={102} fill={INK} fontSize={11} textAnchor="middle">readings</text>
      <rect x={14} y={128} width={116} height={36} rx={6} fill="#2A2F4F" stroke={INK} />
      <text x={72} y={151} fill="#fff" fontSize={11} textAnchor="middle">u_t = α (u_xx + u_yy)</text>
      <text x={72} y={182} fill={INK} fontSize={11} textAnchor="middle">the law of heat</text>
      <path d="M104 52 L176 68 M134 146 L176 132" stroke={INK} strokeWidth={2} strokeDasharray="6 5" />
      {LAYERS.slice(0, -1).flatMap(([x, ys], k) => ys.flatMap((y) => LAYERS[k + 1][1].map((to) => (
        <line key={`${x}-${y}-${to}`} x1={x} y1={y} x2={LAYERS[k + 1][0]} y2={to} stroke={NODE} strokeOpacity={0.35} />
      ))))}
      {LAYERS.flatMap(([x, ys]) => ys.map((y) => <circle key={`${x}-${y}`} cx={x} cy={y} r={9} fill={NODE} />))}
      <path d="M294 70 L342 62 M294 130 L342 142" stroke={INK} strokeWidth={2} />
      <WarmSpot x={390} y={58} size={0.9} />
      <text x={390} y={112} fill={INK} fontSize={11} textAnchor="middle">temperatures</text>
      <text x={390} y={156} fill={FOUND} fontSize={24} textAnchor="middle">α = ?</text>
    </>
  );
}
