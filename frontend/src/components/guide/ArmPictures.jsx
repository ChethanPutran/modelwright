// The drawings of the guided project "Robot apprentice": a two-joint arm over a table with a block and a circle, and
// the demonstrations it copies.
const TABLE = '#2A2340';
const ARM = '#D9DEF2';
const JOINT = '#5E9BF0';
const BLOCK = '#E36A6A';
const GOAL = '#6FBF8E';
const SHOWN = '#FFD678';

// The arm from its base (x, y) through an elbow to its tip, with a camera at the wrist.
const Arm = ({ base, elbow, tip, faded = false }) => (
  <g opacity={faded ? 0.45 : 1}>
    <line x1={base[0]} y1={base[1]} x2={elbow[0]} y2={elbow[1]} stroke={ARM} strokeWidth={10} strokeLinecap="round" />
    <line x1={elbow[0]} y1={elbow[1]} x2={tip[0]} y2={tip[1]} stroke={ARM} strokeWidth={8} strokeLinecap="round" />
    <circle cx={base[0]} cy={base[1]} r={11} fill={JOINT} />
    <circle cx={elbow[0]} cy={elbow[1]} r={7} fill={JOINT} />
    <rect x={tip[0] - 6} y={tip[1] - 6} width={12} height={12} rx={3} fill={SHOWN} />
  </g>
);

const Table = () => <rect x={40} y={20} width={400} height={170} rx={10} fill={TABLE} />;

export function ArmAndBlock() {
  return (
    <>
      <Table />
      <circle cx={360} cy={80} r={26} fill="none" stroke={GOAL} strokeWidth={4} />
      <rect x={232} y={98} width={30} height={30} rx={4} fill={BLOCK} />
      <Arm base={[120, 180]} elbow={[150, 100]} tip={[222, 118]} />
      <rect x={210} y={2} width={60} height={14} rx={3} fill="#3D4C70" />
      <text x={240} y={13} fill="#A9B2D6" fontSize={10} textAnchor="middle">camera</text>
      <text x={240} y={196} fill="#A9B2D6" fontSize={12} textAnchor="middle">"push the red block to the green circle"</text>
    </>
  );
}

// The demonstrator's path (dashed) and the apprentice following it.
export function ShowAndCopy() {
  return (
    <>
      <Table />
      <circle cx={360} cy={80} r={26} fill="none" stroke={GOAL} strokeWidth={4} />
      <rect x={300} y={76} width={30} height={30} rx={4} fill={BLOCK} />
      <path d="M190 150 C210 135 240 125 290 100" fill="none" stroke={SHOWN} strokeWidth={3} strokeDasharray="7 6" />
      <text x={200} y={168} fill={SHOWN} fontSize={12}>shown 100 times</text>
      <Arm base={[120, 180]} elbow={[140, 105]} tip={[190, 150]} faded />
      <Arm base={[120, 180]} elbow={[190, 120]} tip={[288, 98]} />
    </>
  );
}
