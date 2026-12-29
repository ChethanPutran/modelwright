// The Samples tab of a dataset of episodes: the list, and the chosen episode to step through.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Panel } from '../../../components/ui';
import EpisodeReplay from '../../../components/ui/EpisodeReplay';
import RowName from '../../../components/ui/RowName';
import { COMPACT_TABLE_SX } from '../../../components/ui/tableStyles';
import useApiData from '../../../hooks/useApiData';
import { endingText } from '../../../utils/episodes';
import { getEpisode, getEpisodes } from '../api';

export default function EpisodesPanel({ datasetId, version }) {
  const key = `${datasetId}|${version}`;
  const [picked, setPicked] = useState({ key: null, episode: null });
  const [more, setMore] = useState({ key: null, items: [], cursor: null, error: null });
  const load = useCallback(() => getEpisodes(datasetId, version), [datasetId, version]);
  const list = useApiData(load);
  const extra = more.key === key ? more : { items: [], cursor: undefined, error: null };
  const items = [...(list.data?.items || []), ...extra.items];
  const nextCursor = extra.cursor === undefined ? list.data?.next_cursor : extra.cursor;
  const current = (picked.key === key ? picked.episode : null) ?? items[0]?.episode ?? null;
  const loadEpisode = useCallback(
    () => (current === null ? Promise.resolve(null) : getEpisode(datasetId, version, current)),
    [datasetId, version, current],
  );
  const episode = useApiData(loadEpisode);
  const shown = episode.data?.episode === current ? episode.data : null;

  const loadMore = async () => {
    try {
      const page = await getEpisodes(datasetId, version, nextCursor);
      setMore({ key, items: [...extra.items, ...page.items], cursor: page.next_cursor || null, error: null });
    } catch (err) {
      setMore({ ...extra, key, cursor: nextCursor, error: err.message || 'The next episodes could not be loaded.' });
    }
  };

  if (list.error) return <Alert severity="error">{list.error}</Alert>;
  if (!list.data) return <LinearProgress />;
  const withTasks = items.some((e) => e.instruction);
  const cameras = list.data.cameras || [];
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', lg: '1fr 1fr' }, gap: 2, alignItems: 'start' }}>
      <Panel title={`Episodes · ${list.data.environment} · ${list.data.source}`}>
        <Box sx={{ maxHeight: 560, overflow: 'auto' }}>
          <Table size="small" stickyHeader sx={COMPACT_TABLE_SX} aria-label="Episodes">
            <TableHead>
              <TableRow>
                <TableCell>Episode</TableCell>
                {withTasks && <TableCell>Instruction</TableCell>}
                <TableCell align="right">Return</TableCell>
                <TableCell align="right">Steps</TableCell>
                <TableCell>Reached the end</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {items.map((e) => (
                <TableRow key={e.episode} hover selected={e.episode === current} sx={{ cursor: 'pointer' }}
                          onClick={() => setPicked({ key, episode: e.episode })}>
                  <TableCell><RowName aria-pressed={e.episode === current} onClick={() => setPicked({ key, episode: e.episode })}>{e.episode + 1}</RowName></TableCell>
                  {withTasks && <TableCell>{e.instruction || '—'}</TableCell>}
                  <TableCell align="right">{e.total_return == null ? '—' : e.total_return.toFixed(3)}</TableCell>
                  <TableCell align="right">{e.length.toLocaleString()}</TableCell>
                  <TableCell>{endingText(e.finished)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Box>
        {items.length === 0 && <Typography variant="body2" sx={{
          color: "text.secondary"
        }}>The dataset has no episodes.</Typography>}
        {extra.error && <Typography variant="body2" color="error">{extra.error}</Typography>}
        {nextCursor && <Button size="small" sx={{ mt: 1 }} onClick={loadMore}>Show more</Button>}
      </Panel>
      {current !== null && (
        <Panel title={`Episode ${current + 1}${shown?.instruction ? `: ${shown.instruction}` : ''}`}>
          {episode.error && <Alert severity="error">{episode.error}</Alert>}
          {!shown && !episode.error && <LinearProgress />}
          {shown?.steps.length === 0 && <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>The episode has no steps.</Typography>}
          {shown?.steps.length > 0 && (
            <>
              <EpisodeReplay key={`${key}|${current}`} steps={shown.steps} title={`Episode ${current + 1}`} frameWidth={cameras.length > 1 ? 560 : 320} />
              {cameras.length > 0 && <Typography sx={{ fontSize: 12, color: 'text.secondary', mt: 1 }}>{cameras.length > 1 ? `Cameras, left to right: ${cameras.join(', ')}` : `Camera: ${cameras[0]}`}</Typography>}
              {shown.length > shown.steps.length && <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>The first {shown.steps.length.toLocaleString()} of {shown.length.toLocaleString()} steps.</Typography>}
            </>
          )}
        </Panel>
      )}
    </Box>
  );
}
