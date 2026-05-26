import React from 'react';
import ReactDOM from 'react-dom/client';
import './index.css';
import App from './App';
import ErrorBoundary from './app/ErrorBoundary';
import { logComponentEvent } from './services/api';

if (typeof window !== 'undefined' && !window.__docktalkRuntimeDiagnosticsInstalled) {
  window.__docktalkRuntimeDiagnosticsInstalled = true;

  window.addEventListener('error', (event) => {
    console.error('[UI] Global runtime error', {
      message: event?.error?.message || event?.message || 'Unknown runtime error',
      stack: event?.error?.stack || '',
      filename: event?.filename || '',
      lineno: event?.lineno || null,
      colno: event?.colno || null,
    });
  });

  window.addEventListener('unhandledrejection', (event) => {
    console.error('[UI] Unhandled promise rejection', {
      message:
        event?.reason?.message ||
        String(event?.reason || 'Unknown promise rejection'),
      stack: event?.reason?.stack || '',
    });
  });

  logComponentEvent('application bootstrap', {
    strictMode: true,
  });
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>
);
