// The drawings of the guided project "Street eyes": a street crossing, and one cut into tiles that become a sentence.
const ROAD = '#464A56';
const PATH = '#A5A096';
const MUTED = '#A9B2D6';

function Light({ x, y, on }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <path d="M12 60 V96" stroke="#2A2C36" strokeWidth={5} />
      <rect width={24} height={60} rx={5} fill="#1E2029" stroke="#5B607A" />
      <circle cx={12} cy={16} r={8} fill={on === 'red' ? '#F0504B' : '#3A2020'} />
      <circle cx={12} cy={43} r={8} fill={on === 'green' ? '#3CC86A' : '#1E3526'} />
    </g>
  );
}

function Car({ x, y, size = 1 }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${size})`}>
      <path d="M0 0 H92 V-20 H74 L60 -38 H24 L12 -20 H0 Z" fill="#3F78E0" />
      <path d="M20 -20 L28 -33 H42 V-20 Z M47 -20 V-33 H57 L67 -20 Z" fill="#CFE4F5" />
      <circle cx={92} cy={-11} r={4} fill="#FFF0A0" />
      {[20, 72].map((cx) => <circle key={cx} cx={cx} cy={1} r={10} fill="#0D0E14" stroke="#7A8099" strokeWidth={3} />)}
    </g>
  );
}

const Scene = ({ on = 'red' }) => (
  <>
    <rect y={122} width={480} height={56} fill={ROAD} />
    <rect y={178} width={480} height={22} fill={PATH} />
    {[0, 1, 2, 3, 4].map((i) => <rect key={i} x={292 + i * 24} y={122} width={13} height={56} fill="#E6E6E6" opacity={0.85} />)}
    <Light x={424} y={28} on={on} />
    <Car x={96} y={160} size={1.25} />
  </>
);

export const Street = () => <Scene />;

const TILES = 6;
const FRAME = 150;

export function PictureToWords() {
  const side = FRAME / TILES;
  return (
    <>
      <svg x={24} y={25} width={FRAME} height={FRAME} viewBox="90 0 380 200" preserveAspectRatio="xMidYMid slice">
        <rect width={480} height={200} fill="#1A2348" />
        <Scene />
      </svg>
      <g transform="translate(24 25)" stroke="#080A1C" strokeWidth={3} fill="none">
        {Array.from({ length: TILES + 1 }, (_, i) => <path key={i} d={`M${i * side} 0 V${FRAME} M0 ${i * side} H${FRAME}`} />)}
      </g>
      <path d="M190 100 h28 m-9 -8 l9 8 l-9 8" fill="none" stroke={MUTED} strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
      <g fill="#fff" fontSize={19}>
        <text x={238} y={80}>“Red light.</text>
        <text x={246} y={108}>A blue car comes</text>
        <text x={246} y={136}>from the left.”</text>
      </g>
    </>
  );
}
