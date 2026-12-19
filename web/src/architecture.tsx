import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/dm-sans';
import './styles.css';
import './architecture.css';
import ArchitecturePage from './ArchitecturePage';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ArchitecturePage />
  </StrictMode>,
);
