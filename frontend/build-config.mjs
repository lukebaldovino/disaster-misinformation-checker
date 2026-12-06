import { writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const currentDir = dirname(fileURLToPath(import.meta.url));
const targetPath = resolve(currentDir, 'config.js');
const rawBaseUrl = (process.env.TAMARAW_API_BASE_URL || '').trim().replace(/\/+$/, '');

if (rawBaseUrl) {
  let parsed;
  try {
    parsed = new URL(rawBaseUrl);
  } catch {
    throw new Error(`Invalid TAMARAW_API_BASE_URL: "${rawBaseUrl}"`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`TAMARAW_API_BASE_URL must use http or https: "${rawBaseUrl}"`);
  }
}

const content = rawBaseUrl
  ? `// Generated at build time. Contains public API base URL only.\nwindow.TAMARAW_API_BASE_URL = ${JSON.stringify(rawBaseUrl)};\n`
  : `// Default runtime config (falls back to api.js auto-detection).\nwindow.TAMARAW_API_BASE_URL = window.TAMARAW_API_BASE_URL || '';\n`;

writeFileSync(targetPath, content, 'utf8');
console.log(
  rawBaseUrl
    ? `Wrote frontend/config.js with TAMARAW_API_BASE_URL=${rawBaseUrl}`
    : 'Wrote frontend/config.js with default empty TAMARAW_API_BASE_URL fallback',
);
