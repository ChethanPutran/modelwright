// src/main.jsx
import './services/legacyStorage.js'; // first: moves llmPlatform.* keys before anything reads storage
import React from 'react';
import ReactDOM from 'react-dom/client';
import ErrorBoundary from './Error.jsx';
import { StyledEngineProvider } from '@mui/material/styles';
import App from './App.jsx';
import StageCatalogGate from './components/StageCatalogGate.jsx';
import AcceptInvite from './pages/AcceptInvite.jsx';
import { isInvitePage } from './utils/invite.js';
import { followProjectLink } from './services/project.js';
import '@fontsource-variable/inter/wght.css';
import './index.css';

followProjectLink(); // before anything sends X-Project-Id: a link that names its project opens in it (ISS-0680)

const rootElement = document.getElementById('root');

if (rootElement) {
  ReactDOM.createRoot(rootElement).render(
    <React.StrictMode>
      <StyledEngineProvider injectFirst>
        <ErrorBoundary>
          {isInvitePage(window.location.pathname) ? <AcceptInvite /> : (
            <StageCatalogGate>
              <App />
            </StageCatalogGate>
          )}
        </ErrorBoundary>
      </StyledEngineProvider>
    </React.StrictMode>
  );
}