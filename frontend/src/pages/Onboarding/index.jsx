// First-run page (redesign screen "Onboarding"): what hardware was found, the getting-started checklist and sample
// projects that come with data and a ready pipeline. Checklist and samples come from the API. The projects home opens
// it on a first run; "Skip for now" stops that for this user, on the server (POST /onboarding/dismiss).
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Typography, useTheme } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { Panel } from '../../components/ui';
import PageHeading from '../../components/ui/PageHeading';
import MediaCard from '../../components/ui/MediaCard.jsx';
import StepNumber from '../../components/ui/StepNumber.jsx';
import { isProjectChosen, openProject } from '../../services/project.js';
import { pagePath } from '../../navigation/objectRoutes';
import { startTour } from '../../components/tour/startTour.js';
import { errorText, runAction } from '../../utils/plannedAction';
import { dismissOnboarding, getChecklist, instantiateSample, listSamples } from './api';

// Sample card tints per modality key (presentation only).
const TINTS = {
  vision: '#5E9BF0', tabular: '#6FBF8E', text: '#B08AD9', audio: '#F0A85E', time_series: '#7FB7C9',
  image_text: '#7C8CF0', video: '#E07A8B', video_text: '#C97FB7', graph: '#5FB3A8',
};

const CARD = { headerSx: { pt: '14px', pb: '10px', '& .MuiTypography-root': { lineHeight: 'normal' } }, bodySx: { pb: '14px', display: 'flex', flexDirection: 'column', gap: '10px' } };

// The "New here?" picture: data → run → model (presentation only).
function TourPicture() {
  const { palette } = useTheme();
  const accent = palette.primary.main;
  const paper = palette.background.paper;
  return (
    <Box sx={{ height: 120, borderRadius: '8px', bgcolor: 'background.tint', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
      <svg width="200" height="90" viewBox="0 0 200 90" aria-hidden="true">
        <rect x="8" y="30" width="44" height="30" rx="6" fill={paper} stroke={accent} />
        <rect x="78" y="30" width="44" height="30" rx="6" fill={paper} stroke={accent} />
        <rect x="148" y="30" width="44" height="30" rx="6" fill={paper} stroke={palette.success.main} />
        <path d="M52 45h26M122 45h26" stroke={accent} strokeWidth="2" />
        <circle cx="100" cy="45" r="9" fill={accent} />
        <path d="M97 40l7 5-7 5z" fill={paper} />
      </svg>
    </Box>
  );
}

export default function Onboarding() {
  const navigate = useNavigate();
  const [checklist, setChecklist] = useState(null);
  const [samples, setSamples] = useState(null);
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(null);

  useEffect(() => {
    let cancelled = false;
    getChecklist().then((c) => { if (!cancelled) setChecklist(c); })
      .catch((e) => !cancelled && setNotice({ severity: 'error', text: errorText(e) }));
    listSamples().then((s) => { if (!cancelled) setSamples(Array.isArray(s) ? s : []); })
      .catch((e) => { if (!cancelled) { setSamples([]); setNotice({ severity: 'error', text: errorText(e) }); } });
    return () => { cancelled = true; };
  }, []);

  const trySample = async (sample) => {
    setBusy(sample.id);
    const outcome = await runAction(() => instantiateSample(sample.id));
    setBusy(null);
    if (outcome.data) openProject(outcome.data.project.id);
    else setNotice(outcome);
  };

  const skip = async () => {
    await dismissOnboarding().catch(() => { /* not stored: the page may open again next session */ });
    navigate(isProjectChosen() ? '/overview' : '/projects');
  };

  const takeTour = () => startTour().catch((e) => setNotice({ severity: 'error', text: errorText(e) }));

  const progress = checklist?.total ? (100 * checklist.done) / checklist.total : 0;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '26px', maxWidth: 1044, pl: { md: '36px' }, pr: { md: '28px' }, pt: { md: '19px' }, pb: { md: '18px' } }}>
      <PageHeading title=" ">
        <Button variant="outlined" onClick={skip}>Skip for now</Button>
      </PageHeading>
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
        <Typography sx={{ fontSize: 12, fontWeight: 600, color: 'primary.main', letterSpacing: '0.04em', lineHeight: 'normal' }}>MODELWRIGHT</Typography>
        <Typography sx={{ fontSize: 30, fontWeight: 700, lineHeight: 'normal' }}>Welcome to Modelwright</Typography>
        <Typography
          sx={{
            color: "text.secondary",
            fontSize: 14,
            maxWidth: 620,
            lineHeight: 1.5
          }}>
          Build, train and deploy models for images, tables, text and more. Three steps get you from data to a working model.
        </Typography>
      </Box>

      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 1.25fr) minmax(0, 1fr)' } }}>
      <Panel title="Get started" actions={checklist && <Typography variant="caption" sx={{ lineHeight: 'normal' }}>{`${checklist.done} of ${checklist.total} done`}</Typography>} {...CARD}>
        {!checklist ? <LinearProgress /> : (
          <>
            <LinearProgress variant="determinate" value={Math.max(progress, 4)} aria-label="Checklist progress"
              sx={{ height: 6, borderRadius: 3, bgcolor: 'gridline', '& .MuiLinearProgress-bar': { borderRadius: 3 } }} />
            {checklist.steps.map((s, i) => {
              const target = pagePath(s.target);
              const first = checklist.steps.findIndex((x) => !x.done) === i;
              return (
                <Box key={s.id} sx={{ display: 'flex', alignItems: 'center', gap: 1.5, py: 1.25, borderTop: 1, borderColor: 'gridline' }}>
                  <StepNumber n={s.number} state={s.done ? 'done' : first ? 'next' : 'idle'} size={28} />
                  <Box sx={{ flexGrow: 1, display: 'flex', flexDirection: 'column' }}>
                    <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{s.title}</Typography>
                    <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>{s.description}</Typography>
                  </Box>
                  <Button variant={first ? 'contained' : 'outlined'} disabled={!target} onClick={() => navigate(target)} sx={{ flexShrink: 0, ...(first && { px: '14px' }) }}>{s.cta_label}</Button>
                </Box>
              );
            })}
          </>
        )}
      </Panel>
      <Panel title="New here?" {...CARD} sx={{ background: (t) => `linear-gradient(160deg, ${t.palette.home.heroTint}, ${t.palette.background.paper})` }}>
        <TourPicture />
        <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.45 }}>See every section and how to use it. You can skip any part.</Typography>
        <Button variant="outlined" sx={{ alignSelf: 'flex-start' }}
          {...(checklist?.tour_url ? { href: checklist.tour_url, target: '_blank', rel: 'noopener' } : { onClick: takeTour })}>
          Take the tour
        </Button>
      </Panel>
      </Box>

      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
        <Box sx={{ display: 'flex', alignItems: 'baseline', gap: '10px' }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>Try a sample project</Typography>
          <Typography variant="caption" sx={{ lineHeight: 'normal' }}>Comes with data and a ready pipeline. Nothing to set up.</Typography>
        </Box>
        {!samples && <LinearProgress />}
        <Box sx={{ display: 'grid', gap: 1.75, gridTemplateColumns: { xs: '1fr', md: 'repeat(3, minmax(0, 1fr))' } }}>
          {(samples || []).map((s) => (
            <MediaCard
              key={s.id}
              tint={TINTS[s.modality] || '#8E8E93'}
              tag={s.modality_label}
              title={s.title}
              description={s.available ? s.description : s.unavailable_reason || s.description}
              meta={`${s.data_summary} · ${s.estimate}`}
              disabled={!s.available || busy !== null}
              onClick={() => trySample(s)}
            />
          ))}
        </Box>
      </Box>
    </Box>
  );
}
