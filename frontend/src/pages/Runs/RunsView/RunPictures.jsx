// The pictures a generative model made while it trained (GET /pipelines/executions/{id}/pictures): one grid per saved
// step, all from the same noise, with a control to go back through the training. Sounds have a player below their
// spectrograms. Shows nothing for a run without any.
import { useState } from 'react';
import { Box } from '@mui/material';
import ApiImage from '../../../components/ui/ApiImage';
import { ApiAudio } from '../../../components/ui/ApiMedia';
import Panel from '../../../components/ui/Panel';
import SegmentedControl from '../../../components/ui/SegmentedControl';
import { chosenPicture, pictureOptions } from './runPictures';

export default function RunPictures({ pictures }) {
  const [wanted, setWanted] = useState(null);
  const shown = chosenPicture(pictures, wanted);
  if (!shown) return null;
  const options = pictureOptions(pictures);
  return (
    <Panel
      variant="card"
      title={shown.sound_url ? 'Generated sounds' : 'Generated pictures'}
      actions={options.length > 1 && (
        <SegmentedControl variant="pill" ariaLabel="Training step" options={options} value={shown.content_url} onChange={setWanted} />
      )}
    >
      <ApiImage src={shown.content_url} alt={`Pictures made by ${shown.step_name} at step ${shown.step}`}
                sx={{ width: '100%', maxWidth: 560, alignSelf: 'center', borderRadius: '6px' }} />
      {shown.sound_url && (
        <ApiAudio src={shown.sound_url} label={`Sounds made by ${shown.step_name} at step ${shown.step}`}
                  sx={{ maxWidth: 560, alignSelf: 'center' }} />
      )}
    </Panel>
  );
}
