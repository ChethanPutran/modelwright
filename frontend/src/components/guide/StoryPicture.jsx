// The drawings of the guided projects' stories (presentation only): the wells of WellPictures.jsx, the galaxies of GalaxyPictures.jsx, the ship of LogbookPictures.jsx, the street of StreetPictures.jsx, the storm of StormPictures.jsx, the grid of GridPictures.jsx, the rover of RoverPictures.jsx, the arm of ArmPictures.jsx, the plate of PlatePictures.jsx, the forest of ForestPictures.jsx, the sea of JellyfishPictures.jsx, a night sky, a planet passing in front of its star
// while the brightness below dips, and many stars at once. Still for people who prefer reduced motion.
import { Box } from '@mui/material';
import { Galaxies, NoiseToGalaxy } from './GalaxyPictures.jsx';
import { Logbook, ShipAtSea } from './LogbookPictures.jsx';
import { ClipAndQuestion, ForestCamera } from './ForestPictures.jsx';
import { Messages, PowerGrid } from './GridPictures.jsx';
import { JellyfishAtSea, NoiseToFilm } from './JellyfishPictures.jsx';
import { RoverTarget, TrialAndError } from './RoverPictures.jsx';
import { ArmAndBlock, ShowAndCopy } from './ArmPictures.jsx';
import { HotPlate, NetworkAndLaw } from './PlatePictures.jsx';
import { ClipToCubes, StormRadar } from './StormPictures.jsx';
import { PictureToWords, Street } from './StreetPictures.jsx';
import { Survey, Wells } from './WellPictures.jsx';

const W = 480;
const H = 200;
const NIGHT = '#080A1C';
const STAR = '#FFD678';
const TRANSIT_SECONDS = 6;
// The planet and the point on the curve cross the picture together; the dip lies where the planet covers the star.
const CURVE = 'M20 158 H186 C200 158 200 182 214 182 H266 C280 182 280 158 294 158 H460';

// Fixed pseudo-random points, so that every render draws the same sky.
const spread = (n, seed) => Array.from({ length: n }, (_, i) => {
  const at = (k) => { const v = Math.sin((i + 1) * k + seed) * 43758.5453; return v - Math.floor(v); };
  return { x: 10 + at(12.9898) * (W - 20), y: 10 + at(78.233) * (H - 20), r: 0.6 + at(37.719) * 1.6, delay: at(4.581) * 4 };
});
const SKY = spread(90, 1);
const FEW = spread(26, 5);

function Stars({ stars }) {
  return stars.map((s) => <circle key={`${s.x}`} className="twinkle" style={{ animationDelay: `-${s.delay}s` }} cx={s.x} cy={s.y} r={s.r} fill="#fff" />);
}

function Transit() {
  return (
    <>
      <Stars stars={FEW} />
      <circle cx={W / 2} cy={72} r={52} fill={STAR} opacity={0.18} />
      <circle cx={W / 2} cy={72} r={40} fill={STAR} />
      <circle className="planet" cx={0} cy={80} r={9} fill="#1B2140" stroke="#5E78C8" strokeWidth={1} />
      <text x={20} y={146} fill="#A9B2D6" fontSize={11}>Light we see</text>
      <path d={CURVE} fill="none" stroke={STAR} strokeOpacity={0.35} strokeWidth={2} />
      <path className="trace" d={CURVE} pathLength={1} fill="none" stroke={STAR} strokeWidth={3} strokeLinecap="round" />
    </>
  );
}

function ManyStars() {
  // One small brightness curve per star; a single one has a dip.
  return Array.from({ length: 24 }, (_, i) => {
    const x = 16 + (i % 6) * 76;
    const y = 30 + Math.floor(i / 6) * 46;
    const planet = i === 15;
    const wobble = 3 + (i * 7) % 5;
    const d = planet
      ? `M${x} ${y} h22 l5 16 h12 l5 -16 h20`
      : `M${x} ${y} q8 ${-wobble} 16 0 t16 0 t16 0 t16 0`;
    return <path key={i} className={planet ? 'twinkle' : undefined} d={d} fill="none" stroke={planet ? STAR : '#6F7BB0'} strokeWidth={planet ? 2.5 : 1.5} strokeLinecap="round" strokeLinejoin="round" />;
  });
}

const PICTURES = {
  night_sky: { draw: () => <Stars stars={SKY} />, label: 'A sky full of stars' },
  transit: { draw: Transit, label: 'A planet passes in front of its star, and the light we see drops for a moment' },
  many_stars: { draw: ManyStars, label: 'The brightness of many stars over time; one of them dips' },
  wells: { draw: Wells, label: 'Wells of different depths; some end in a layer of the ground that holds arsenic' },
  survey: { draw: Survey, label: 'A table of wells with missing readings and a row that is there twice' },
  galaxies: { draw: Galaxies, label: 'Many galaxies, some with spiral arms and some smooth' },
  jellyfish: { draw: JellyfishAtSea, label: 'Three glowing jellyfish swim in dark water' },
  noise_to_film: { draw: NoiseToFilm, label: 'Three pictures of noise turn into three pictures of a swimming jellyfish' },
  noise_to_galaxy: { draw: NoiseToGalaxy, label: 'Four pictures in a row: noise turns into a spiral galaxy' },
  ship_at_sea: { draw: ShipAtSea, label: 'A sailing ship on the waves' },
  logbook: { draw: Logbook, label: 'A handwritten logbook entry, and the same weather as a clean record' },
  street: { draw: Street, label: 'A street crossing with a red light and a car' },
  storm_radar: { draw: StormRadar, label: 'A storm on a round radar screen' },
  power_grid: { draw: PowerGrid, label: 'A power plant and houses joined by lines; behind a broken house the lights are out' },
  forest_camera: { draw: ForestCamera, label: 'A fox walks past a camera in a forest at night' },
  clip_and_question: { draw: ClipAndQuestion, label: 'Pictures of a clip and the letters of a question lead to an answer' },
  messages: { draw: Messages, label: 'News of the power plant reaches one more house with every round' },
  clip_to_cubes: { draw: ClipToCubes, label: 'The frames of a clip, and the clip cut into cubes' },
  picture_to_words: { draw: PictureToWords, label: 'A picture cut into tiles, and the sentence that describes it' },
  rover_target: { draw: RoverTarget, label: 'A rover on dusty ground, its charging pad far away, and gusts of wind between them' },
  trial_and_error: { draw: TrialAndError, label: 'Three tries of the rover: two miss and earn little, one reaches the pad and earns the most' },
  arm_and_block: { draw: ArmAndBlock, label: 'A robot arm over a table, a red block near its hand and a green circle beyond it, a camera above' },
  show_and_copy: { draw: ShowAndCopy, label: 'The dashed path a demonstrator showed, and the arm following it to push the block to the circle' },
  hot_plate: { draw: HotPlate, label: 'A metal plate with a warm spot under a heat camera, and the noisy picture the camera makes of it' },
  network_and_law: { draw: NetworkAndLaw, label: 'Noisy readings and the law of heat both lead into a network, which gives the temperatures and the number alpha' },
};

export default function StoryPicture({ name }) {
  const picture = PICTURES[name];
  if (!picture) return null;
  const Drawing = picture.draw;
  return (
    <Box
      component="svg"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={picture.label}
      sx={{
        display: 'block', width: '100%', bgcolor: NIGHT,
        '@keyframes twinkle': { '0%, 100%': { opacity: 1 }, '50%': { opacity: 0.35 } },
        '@keyframes cross': { from: { transform: 'translateX(20px)' }, to: { transform: 'translateX(460px)' } },
        '@keyframes trace': { from: { strokeDashoffset: 1 }, to: { strokeDashoffset: 0 } },
        '& .planet': { transform: 'translateX(240px)' },
        '@media (prefers-reduced-motion: no-preference)': {
          '& .twinkle': { animation: 'twinkle 4s ease-in-out infinite' },
          '& .planet': { animation: `cross ${TRANSIT_SECONDS}s linear infinite` },
          '& .trace': { strokeDasharray: 1, animation: `trace ${TRANSIT_SECONDS}s linear infinite` },
        },
      }}
    >
      <Drawing />
    </Box>
  );
}
