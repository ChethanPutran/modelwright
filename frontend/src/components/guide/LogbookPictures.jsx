// The drawings of the guided project "Ship's log": a sailing ship at sea, and a logbook page beside a clean record.
const SAIL = '#E9E4D4';
const WOOD = '#A9713F';
const WAVE = '#5E78C8';
const MUTED = '#A9B2D6';

const wave = (y, shift) => `M${-40 + shift} ${y} ${Array.from({ length: 14 }, () => 'q10 -9 20 0 t20 0').join(' ')}`;

export function ShipAtSea() {
  return (
    <>
      <circle cx={392} cy={46} r={20} fill="#FFD678" />
      <g transform="translate(228 146)">
        <path d="M-62 -14 H66 L48 14 H-46 Z" fill={WOOD} />
        <path d="M-24 -14 V-112 M26 -14 V-98" stroke={WOOD} strokeWidth={4} />
        <g fill={SAIL}>
          <path d="M-48 -104 H-2 Q8 -84 -2 -66 H-48 Q-38 -84 -48 -104 Z" />
          <path d="M-52 -60 H2 Q12 -40 2 -22 H-52 Q-42 -40 -52 -60 Z" />
          <path d="M8 -92 H46 Q56 -74 46 -58 H8 Q18 -74 8 -92 Z" />
          <path d="M8 -52 H48 Q58 -36 48 -22 H8 Q18 -36 8 -52 Z" />
        </g>
        <path d="M-24 -112 h18 l-6 5 l6 5 h-18 Z" fill="#E36A6A" />
      </g>
      <g fill="none" strokeWidth={3} strokeLinecap="round">
        <path d={wave(162, 0)} stroke={WAVE} />
        <path d={wave(176, 14)} stroke={WAVE} opacity={0.6} />
        <path d={wave(190, 4)} stroke={WAVE} opacity={0.35} />
      </g>
    </>
  );
}

const ENTRY = ['4 Aug 1857.', 'Fresh gale from SW,', 'rain, bar 29.41'];
const RECORD = [['date', '1857-08-04'], ['wind', 'SW'], ['force', '8'], ['bar', '29.41'], ['sky', 'rain']];

export function Logbook() {
  return (
    <>
      <g transform="translate(28 34)">
        <rect width={190} height={132} rx={4} fill={SAIL} />
        {ENTRY.map((line, i) => (
          <g key={line}>
            <text x={16} y={40 + i * 32} fill="#4A3524" fontSize={17} fontStyle="italic" fontFamily="Georgia, serif">{line}</text>
            <path d={`M14 ${47 + i * 32} h162`} stroke="#B9AE93" />
          </g>
        ))}
      </g>
      <path d="M232 100 h26 m-9 -8 l9 8 l-9 8" fill="none" stroke={MUTED} strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
      <g transform="translate(274 34)">
        <rect width={178} height={132} rx={4} fill="none" stroke={WAVE} />
        {RECORD.map(([name, value], i) => (
          <g key={name} fontSize={13} fontFamily="monospace">
            <text x={14} y={26 + i * 23} fill={MUTED}>{name}</text>
            <text x={76} y={26 + i * 23} fill="#fff">{value}</text>
          </g>
        ))}
      </g>
    </>
  );
}
