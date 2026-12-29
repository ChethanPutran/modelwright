// src/App.jsx
import React, { Suspense, lazy, useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ThemeProvider } from '@mui/material/styles';
import { LinearProgress } from '@mui/material';
import CssBaseline from '@mui/material/CssBaseline';

import Navigation from './components/Navigation.jsx';
import AdminOnly from './components/AdminOnly.jsx';
import { lightTheme, darkTheme, globalStyles } from './components/Theme.jsx';
import { WebSocketProvider } from './context/WebSocketContext.jsx';
import { SettingsProvider } from './context/SettingsContext.jsx';
import { currentStep, useTourStore } from './components/tour/tourStore.js';
import './App.css';
import { isProjectChosen } from './services/project.js';

// One chunk per page, loaded on first visit (ISS-0010).
const Dashboard = lazy(() => import('./pages/Dashboard'));
const Settings = lazy(() => import('./pages/Settings'));
const Plugins = lazy(() => import('./pages/Plugins'));
const ModelStudio = lazy(() => import('./pages/ModelStudio'));
const ModelGraphs = lazy(() => import('./pages/ModelStudio/GraphList.jsx'));
const OverStudio = lazy(() => import('./pages/ModelStudio').then((m) => ({ default: m.OverStudio })));
const Datasets = lazy(() => import('./pages/Datasets'));
const Projects = lazy(() => import('./pages/Projects'));
const Overview = lazy(() => import('./pages/Overview'));
const Compute = lazy(() => import('./pages/Compute'));
const MachineDetail = lazy(() => import('./pages/Compute/MachineDetail'));
const Team = lazy(() => import('./pages/Team'));
const Secrets = lazy(() => import('./pages/Secrets'));
const AuditLog = lazy(() => import('./pages/AuditLog'));
const ApiSdk = lazy(() => import('./pages/ApiSdk'));
const Federated = lazy(() => import('./pages/Federated'));
const Classroom = lazy(() => import('./pages/Classroom'));
const Bundles = lazy(() => import('./pages/Bundles'));
const Templates = lazy(() => import('./pages/Templates'));
const Automations = lazy(() => import('./pages/Automations'));
const DataPipelines = lazy(() => import('./pages/DataPipelines'));
const DataPipelineEditor = lazy(() => import('./pages/DataPipelines/Editor.jsx'));
const DataGenerators = lazy(() => import('./pages/DataGenerators'));
const DataGeneratorEditor = lazy(() => import('./pages/DataGenerators/Editor.jsx'));
const ImportModel = lazy(() => import('./pages/ImportModel'));
const ComponentLibrary = lazy(() => import('./pages/ModelStudio/components/views/ComponentLibrary.jsx'));
const TaskWizard = lazy(() => import('./pages/TaskWizard'));
const Onboarding = lazy(() => import('./pages/Onboarding'));
const Models = lazy(() => import('./pages/Models'));
const ModelExport = lazy(() => import('./pages/Models/Export'));
const ModelCard = lazy(() => import('./pages/Models/ModelCard'));
const Evaluation = lazy(() => import('./pages/Evaluation'));
const Deployments = lazy(() => import('./pages/Deployments'));
const Monitoring = lazy(() => import('./pages/Deployments/Monitoring'));
const Rollout = lazy(() => import('./pages/Deployments/Rollout'));
const BatchInference = lazy(() => import('./pages/BatchInference'));
const DatasetExplorer = lazy(() => import('./pages/Datasets/Explorer'));
const DataSources = lazy(() => import('./pages/DataSources'));
const Labeling = lazy(() => import('./pages/Labeling'));
const Recipes = lazy(() => import('./pages/Recipes'));
const Sweeps = lazy(() => import('./pages/Sweeps'));
const Pipelines = lazy(() => import('./pages/Pipelines'));
const PipelineOverview = lazy(() => import('./pages/Pipelines/Overview.jsx'));
const Checkpoints = lazy(() => import('./pages/Runs/Checkpoints'));
const CheckpointRuns = lazy(() => import('./pages/Runs/Checkpoints/RunList'));
const FailedRun = lazy(() => import('./pages/Runs/FailedRun'));
const Lineage = lazy(() => import('./pages/Runs/Lineage'));
const Compare = lazy(() => import('./pages/Runs/Compare'));

const APPEARANCE_KEY = 'modelwright.appearance';

function App() {
  // Light or dark appearance, remembered in this browser; the first visit follows the system setting.
  const [isDarkMode, setIsDarkMode] = useState(() => {
    const saved = window.localStorage.getItem(APPEARANCE_KEY);
    if (saved) return saved === 'dark';
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
  });

  // The tour's steps open every page, also before a project is chosen (they then show the default project).
  const touring = useTourStore((s) => Boolean(currentStep(s)));

  const toggleTheme = () => {
    const next = !isDarkMode;
    window.localStorage.setItem(APPEARANCE_KEY, next ? 'dark' : 'light');
    setIsDarkMode(next);
  };

  // Inject global styles exactly once
  useEffect(() => {
    const styleSheet = document.createElement('style');
    styleSheet.id = 'global-styles';
    styleSheet.textContent = Object.entries(globalStyles)
      .map(([key, value]) => `${key} ${value}`)
      .join('\n');
    document.head.appendChild(styleSheet);

    return () => {
      // Clean up on unmount (helpful in HMR / StrictMode)
      document.getElementById('global-styles')?.remove();
    };
  }, []);

  return (
    <ThemeProvider theme={isDarkMode ? darkTheme : lightTheme}>
      <CssBaseline />
      <SettingsProvider>
        <WebSocketProvider>
          <BrowserRouter>
            <Navigation isDarkMode={isDarkMode} onToggleTheme={toggleTheme}>
              <Suspense fallback={<LinearProgress />}>
              {/* A browser that has not opened a project yet starts on the projects page (ISS-0057), or on the
                  welcome page the projects home opens on a first run. */}
              {!isProjectChosen() && !touring ? (
              <Routes>
                <Route path="/welcome" element={<Onboarding />} />
                <Route path="*" element={<Projects />} />
              </Routes>
              ) : (
              <Routes>
                {/* Dashboard also has its own Settings drawer, so /settings
                    is a standalone page — keep both or delete one. */}
                <Route path="/projects" element={<Projects />} />
                <Route path="/" element={<Navigate to="/overview" replace />} />
                <Route path="/overview" element={<Overview />} />
                <Route path="/dashboard" element={<Dashboard />} />
                <Route path="/studio/models" element={<ModelGraphs />} />
                <Route path="/studio/models/new" element={<ModelStudio />} />
                <Route path="/studio/models/:graphId" element={<ModelStudio />} />
                <Route path="/studio/import" element={<OverStudio><ImportModel /></OverStudio>} />
                <Route path="/studio/components" element={<ComponentLibrary />} />
                <Route path="/new" element={<OverStudio><TaskWizard /></OverStudio>} />
                <Route path="/welcome" element={<Onboarding />} />
                <Route path="/datasets" element={<Datasets />} />
                <Route path="/models" element={<Models />} />
                <Route path="/models/:modelName" element={<Models />} />
                <Route path="/models/:modelName/versions/:version/export" element={<ModelExport />} />
                <Route path="/models/:modelName/versions/:version/card" element={<ModelCard />} />
                <Route path="/evaluation" element={<Evaluation />} />
                <Route path="/evaluation/:reportId" element={<Evaluation />} />
                <Route path="/deployments" element={<Deployments />} />
                <Route path="/deployments/:deploymentId" element={<Deployments />} />
                <Route path="/deployments/:deploymentId/monitoring" element={<Monitoring />} />
                <Route path="/deployments/:deploymentId/rollouts" element={<Rollout />} />
                <Route path="/deployments/:deploymentId/rollouts/:rolloutId" element={<Rollout />} />
                <Route path="/batch-inference" element={<BatchInference />} />
                <Route path="/datasets/:datasetId" element={<DatasetExplorer />} />
                <Route path="/data-sources" element={<DataSources />} />
                <Route path="/labeling" element={<Labeling />} />
                <Route path="/labeling/:taskId" element={<Labeling />} />
                <Route path="/recipes" element={<Recipes />} />
                <Route path="/recipes/:recipeId" element={<Recipes />} />
                <Route path="/pipelines" element={<Pipelines />} />
                <Route path="/pipelines/:pipelineId" element={<Dashboard />} />
                <Route path="/pipelines/:pipelineId/overview" element={<PipelineOverview />} />
                <Route path="/sweeps" element={<Sweeps />} />
                <Route path="/sweeps/:sweepId" element={<Sweeps />} />
                <Route path="/checkpoints" element={<CheckpointRuns />} />
                <Route path="/runs/:executionId/checkpoints" element={<Checkpoints />} />
                <Route path="/runs/:executionId/failure" element={<FailedRun />} />
                <Route path="/lineage" element={<Lineage />} />
                <Route path="/compare" element={<Compare />} />
                <Route path="/federated" element={<Federated />} />
                <Route path="/settings" element={<AdminOnly what="Settings"><Settings /></AdminOnly>} />
                <Route path="/access" element={<Navigate to="/team" replace />} />
                <Route path="/compute" element={<AdminOnly what="Compute"><Compute /></AdminOnly>} />
                <Route path="/compute/machines/:machineId" element={<AdminOnly what="the machine page"><MachineDetail /></AdminOnly>} />
                <Route path="/team" element={<Team />} />
                <Route path="/secrets" element={<Secrets />} />
                <Route path="/plugins" element={<Plugins />} />
                <Route path="/audit" element={<AuditLog />} />
                <Route path="/sdk" element={<ApiSdk />} />
                <Route path="/bundles" element={<Bundles />} />
                <Route path="/classroom" element={<Classroom />} />
                <Route path="/templates" element={<Templates />} />
                <Route path="/automations" element={<Automations />} />
                <Route path="/data-pipelines" element={<DataPipelines />} />
                <Route path="/data-pipelines/:id" element={<DataPipelineEditor />} />
                <Route path="/data-generators" element={<DataGenerators />} />
                <Route path="/data-generators/:id" element={<DataGeneratorEditor />} />
                <Route path="*" element={<Navigate to="/overview" replace />} />
              </Routes>
              )}
              </Suspense>
            </Navigation>
          </BrowserRouter>
        </WebSocketProvider>
      </SettingsProvider>
    </ThemeProvider>
  );
}

export default App;