// New-from-template and open-saved dialog (d10 §12.1). Templates come from GET /model-studio/templates.
import { useState } from 'react';
import {
  Alert,
  Box,
  Card,
  CardActionArea,
  CardContent,
  CircularProgress,
  Dialog,
  DialogContent,
  DialogTitle,
  IconButton,
  List,
  ListItemButton,
  ListItemText,
  Tab,
  Tabs,
  Tooltip,
  Typography,
} from '@mui/material';
import { DeleteOutlineOutlined } from '@mui/icons-material';
import { DesignIcon } from '../../../components/ui';

const GraphDialog = ({ open, initialTab, templates, saved, savedError, savedLoading, onClose, onTemplate, onOpen, onDelete }) => {
  const [tab, setTab] = useState(initialTab || 'templates');
  return (
    <Dialog open={open} onClose={onClose} maxWidth="md" fullWidth>
      <DialogTitle sx={{ pb: 0 }}>Model graphs</DialogTitle>
      <Tabs value={tab} onChange={(_, v) => setTab(v)} sx={{ px: 3 }}>
        <Tab value="templates" label="New from template" />
        <Tab value="saved" label="Open saved" />
      </Tabs>
      <DialogContent dividers sx={{ minHeight: 320 }}>
        {tab === 'templates' && (
          <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))', gap: 1.5 }}>
            {templates.map((t) => (
              <Card key={t.id} variant="outlined">
                <CardActionArea onClick={() => onTemplate(t)} sx={{ height: '100%' }}>
                  <CardContent>
                    <Typography variant="subtitle2" sx={{ fontWeight: 700, display: 'flex', alignItems: 'center', gap: '7px' }}>
                      <DesignIcon name={t.icon} size={16} color="primary.main" />
                      {t.name}
                    </Typography>
                    <Typography variant="caption" sx={{ color: 'primary.main', display: 'block' }}>
                      {t.task}
                    </Typography>
                    <Typography variant="body2" sx={{ color: 'text.secondary', mt: 0.5 }}>
                      {t.package?.definitions?.Model?.doc || `${t.package?.definitions?.Model?.nodes?.length || 0} nodes`}
                    </Typography>
                  </CardContent>
                </CardActionArea>
              </Card>
            ))}
          </Box>
        )}
        {tab === 'saved' && savedLoading && <CircularProgress size={20} />}
        {tab === 'saved' && savedError && <Alert severity="error">{savedError}</Alert>}
        {tab === 'saved' && !savedLoading && !savedError && saved.length === 0 && (
          <Typography variant="body2" sx={{ color: 'text.secondary' }}>
            No saved graphs yet. Use Save in the toolbar.
          </Typography>
        )}
        {tab === 'saved' && saved.length > 0 && (
          <List dense>
            {saved.map((g) => (
              <ListItemButton key={g.id} onClick={() => onOpen(g.id)}>
                <ListItemText
                  primary={g.name}
                  secondary={`${g.id} · ${g.revision_count} revision${g.revision_count === 1 ? '' : 's'} · updated ${new Date(
                    g.updated_at,
                  ).toLocaleString()}`}
                />
                <Tooltip title="Delete">
                  <IconButton
                    edge="end"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(g.id);
                    }}
                  >
                    <DeleteOutlineOutlined />
                  </IconButton>
                </Tooltip>
              </ListItemButton>
            ))}
          </List>
        )}
      </DialogContent>
    </Dialog>
  );
};

export default GraphDialog;
