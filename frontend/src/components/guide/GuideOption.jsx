// A guided project to pick: its drawing, title and what it is about.
import { Box, ButtonBase, Typography } from '@mui/material';
import StoryPicture from './StoryPicture.jsx';

export default function GuideOption({ guide, onPick }) {
  return (
    <ButtonBase onClick={onPick}
      sx={{ display: 'flex', width: '100%', textAlign: 'left', alignItems: 'stretch', borderRadius: '10px', overflow: 'hidden', border: 1, borderColor: 'divider', '&:hover, &:focus-visible': { borderColor: 'primary.main' } }}>
      <Box sx={{ width: 132, flexShrink: 0, display: 'flex', alignItems: 'center', bgcolor: '#080A1C' }}><StoryPicture name={guide.picture} /></Box>
      <Box sx={{ p: '10px 14px' }}>
        <Typography sx={{ fontSize: 13, fontWeight: 600 }}>{guide.title}</Typography>
        <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.45 }}>{`${guide.description} Step by step, ${guide.estimate}.`}</Typography>
      </Box>
    </ButtonBase>
  );
}
