// The drawings of the guided project "Forest camera": a fox in front of a camera, and a clip read beside a question.
const FOX = '#E87828';
const TREE = '#2B3C44';
const GRASS = '#1F4C38';
const MUTED = '#A9B2D6';

const Fox = ({ x, y, size = 1 }) => (
  <g transform={`translate(${x} ${y}) scale(${size})`}>
    <path d="M-34 -18 Q-62 -36 -78 -18 Q-60 -8 -34 -8 Z" fill={FOX} />
    <path d="M-78 -18 Q-70 -28 -64 -26 L-66 -13 Z" fill="#fff" />
    <path d="M-34 0 V-18 Q-10 -28 22 -20 L34 -36 L38 -26 L46 -34 L48 -20 L62 -10 L46 -6 L32 0 Z" fill={FOX} />
    <g stroke={FOX} strokeWidth={6} strokeLinecap="round"><path d="M-28 -4 L-34 18 M-18 -2 L-14 18 M22 -4 L18 18 M30 -4 L38 18" /></g>
    <circle cx={47} cy={-17} r={2} fill="#1A1206" />
  </g>
);

export function ForestCamera() {
  return (
    <>
      <circle cx={70} cy={38} r={16} fill="#F2EBC8" />
      {[24, 128, 300, 448].map((x) => <rect key={x} x={x} width={16} height={160} fill={TREE} />)}
      <rect y={156} width={480} height={44} fill={GRASS} />
      <Fox x={222} y={146} />
      <g transform="translate(372 44)">
        <path d="M0 22 L-190 70 V136 Z" fill="#F2EBC8" opacity={0.08} />
        <rect width={46} height={40} rx={6} fill="#4A5470" stroke="#7F8DBB" strokeWidth={2} />
        <circle cx={14} cy={20} r={9} fill="#0D1020" stroke={MUTED} strokeWidth={2} />
        <circle cx={35} cy={11} r={3} fill="#F0504B" />
      </g>
    </>
  );
}

const QUESTION = 'Which way?';

export function ClipAndQuestion() {
  return (
    <>
      {[0, 1, 2].map((i) => (
        <g key={i} transform={`translate(${26 + i * 78} 34)`}>
          <rect width={70} height={56} rx={4} fill="#121C30" stroke="#7F8DBB" />
          <rect y={44} width={70} height={12} fill={GRASS} />
          <Fox x={24 + i * 12} y={43} size={0.32} />
        </g>
      ))}
      <g transform="translate(26 116)">
        {[...QUESTION].map((letter, i) => (
          <g key={i} transform={`translate(${i * 23} 0)`}>
            <rect width={20} height={28} rx={3} fill="#24305A" stroke="#7F8DBB" />
            <text x={10} y={19} fill="#fff" fontSize={14} textAnchor="middle">{letter}</text>
          </g>
        ))}
      </g>
      <path d="M272 62 C300 62 292 100 316 100 M272 130 C300 130 292 100 316 100 m-9 -7 l9 7 l-9 7" fill="none" stroke={MUTED} strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
      <text x={334} y={107} fill="#fff" fontSize={19}>“To the right.”</text>
    </>
  );
}
