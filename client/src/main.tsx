import React from 'react';
import ReactDOM from 'react-dom/client';
import { AppTooltipProvider } from './components/ui/Tooltip';
import '@fontsource-variable/noto-sans-sc';
import App from './App';
import { FishingOverlayApp } from './components/FishingOverlayApp';
import MinimapOverlay from './windows/MinimapOverlay';
import { installAutoTruncateTitle } from './utils/autoTruncateTitle';
import './i18n';
import './index.css';
import './maapetit.css';

const windowParam = new URLSearchParams(window.location.search).get('window');
const isFishingOverlay = windowParam === 'fishing-overlay';
const isMinimapWindow = windowParam === 'minimap';

if (isFishingOverlay) {
  document.documentElement.classList.add('maapetit-overlay-window');
  document.body.classList.add('maapetit-overlay-window');
} else if (isMinimapWindow) {
  document.documentElement.classList.add('minimap-transparent');
} else {
  installAutoTruncateTitle();
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    {isFishingOverlay ? (
      <FishingOverlayApp />
    ) : isMinimapWindow ? (
      <MinimapOverlay />
    ) : (
      <AppTooltipProvider delayDuration={300}>
        <App />
      </AppTooltipProvider>
    )}
  </React.StrictMode>,
);
