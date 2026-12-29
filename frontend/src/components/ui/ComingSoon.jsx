// A screen whose backend is not built yet (federated learning, plugins, classroom). It shows no data: the
// backend answers 501 and the platform never makes example data up for the screen (d21).
import { Box, Typography } from '@mui/material';
import PageHeading from './PageHeading';
import ViewFrame from './ViewFrame';

const TEXT = 'This feature is not available yet. It is planned, and nothing is shown until its backend exists.';

export default function ComingSoon({ title, panel = false, onClose }) {
  if (panel) {
    return (
      <ViewFrame panel width={400} onClose={onClose} title={title}>
        <Typography
          variant="body2"
          sx={{
            color: "text.secondary",
            p: 2
          }}>{TEXT}</Typography>
      </ViewFrame>
    );
  }
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px', p: '18px 22px' }}>
      <PageHeading title={title} subtitle="Coming soon" />
      <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>{TEXT}</Typography>
    </Box>
  );
}
