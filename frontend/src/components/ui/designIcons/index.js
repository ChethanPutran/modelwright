// Icon paths from the proposed designs, one file per screen group so groups can add icons independently.
import admin from './admin.js';
import catalog from './catalog.js';
import data from './data.js';
import home from './home.js';
import shell from './shell.js';
import ship from './ship.js';
import studio from './studio.js';

export const DESIGN_ICONS = { ...catalog, ...shell, ...home, ...studio, ...data, ...ship, ...admin };
