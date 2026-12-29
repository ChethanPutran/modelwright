// The guided projects to pick from, as a grid of cards: each has its drawing, title, what it is about and how long it
// takes. One column on a phone.
import { Box, ButtonBase, Typography } from '@mui/material';
import StoryPicture from './StoryPicture.jsx';

function GuideOption({ guide, onPick }) {
  return (
    <ButtonBase onClick={onPick}
      sx={{ display: 'flex', flexDirection: 'column', width: '100%', height: '100%', textAlign: 'left', alignItems: 'stretch', justifyContent: 'flex-start', borderRadius: '10px', overflow: 'hidden', border: 1, borderColor: 'divider', '&:hover, &:focus-visible': { borderColor: 'primary.main' } }}>
      <Box sx={{ bgcolor: '#080A1C' }}><StoryPicture name={guide.picture} /></Box>
      <Box sx={{ p: '10px 14px 12px', flexGrow: 1, display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{guide.title}</Typography>
        <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.45, flexGrow: 1 }}>{guide.description}</Typography>
        <Typography sx={{ fontSize: 12, color: 'text.secondary', mt: '4px', '&::first-letter': { textTransform: 'uppercase' } }}>{guide.estimate}</Typography>
      </Box>
    </ButtonBase>
  );
}

export default function GuideGrid({ guides, onPick }) {
  return (
    <Box component="ul" sx={{ listStyle: 'none', m: 0, p: 0, display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(230px, 1fr))', gap: '12px' }}>
      {guides.map((g) => <li key={g.id}><GuideOption guide={g} onPick={() => onPick(g)} /></li>)}
    </Box>
  );
}
