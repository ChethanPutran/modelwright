// Project bundle (d21 "Bundle"): the design's dialog over the project overview. Export the current project as one
// signed .mwbundle, or import one after a preview. Closing the dialog returns to the overview.
import { useState } from 'react';
import { Alert, Box, Dialog, LinearProgress, Typography } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import SegmentedControl from '../../components/ui/SegmentedControl';
import { useApiData } from '../../hooks/useApiData';
import Overview from '../Overview';
import { loadExport } from './api';
import ExportPanel from './ExportPanel';
import ImportPanel from './ImportPanel';

const MODES = [{ id: 'export', label: 'Export' }, { id: 'import', label: 'Import' }];

export default function Bundles() {
  const navigate = useNavigate();
  const { data, error, loading } = useApiData(loadExport);
  const preview = data?.preview;
  const [mode, setMode] = useState('export');
  const cancel = () => navigate('/overview');

  return (
    <>
      <Overview />
      <Dialog
        open onClose={cancel} aria-labelledby="bundle-title"
        sx={{ '& .MuiDialog-container': { alignItems: 'flex-start' } }}
        slotProps={{
          backdrop: { sx: { bgcolor: 'rgba(30, 30, 35, 0.28)' } },
          paper: {
            sx: {
              width: 622, maxWidth: '90%', m: 0, mt: { xs: '16px', sm: '70px' }, maxHeight: { xs: 'calc(100% - 32px)', sm: 'calc(100% - 86px)' }, borderRadius: '14px', border: 1, borderColor: 'line.frame',
              boxShadow: '0 30px 80px rgba(0,0,0,0.30)', overflow: 'hidden auto', backgroundImage: 'none', lineHeight: 'normal',
            },
          },
        }}
      >
        <Box sx={{ p: '16px 20px 12px', display: 'flex', flexWrap: { xs: 'wrap', sm: 'nowrap' }, alignItems: 'center', gap: '10px', borderBottom: 1, borderColor: 'divider' }}>
          <Box sx={{ display: 'flex', flexDirection: 'column', flex: { xs: '1 1 100%', sm: '1 1 auto' } }}>
            <Typography id="bundle-title" sx={{ fontSize: 15, fontWeight: 700, lineHeight: 'normal' }}>Project bundle</Typography>
            <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>
              {`Move "${data?.projectName || 'this project'}" to another machine or share it with a class`}
            </Typography>
          </Box>
          <SegmentedControl variant="pill" ariaLabel="Export or import" options={MODES} value={mode} onChange={setMode} />
        </Box>
        {loading && <LinearProgress />}
        {error && <Alert severity="error" sx={{ m: 2 }}>Could not load the export preview: {error}</Alert>}
        {preview && mode === 'export' && <ExportPanel preview={preview} onCancel={cancel} />}
        {mode === 'import' && <ImportPanel onCancel={cancel} />}
      </Dialog>
    </>
  );
}
