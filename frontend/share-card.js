import { API_BASE_URL } from './api.js';

const VERDICT_META = {
  SUPPORTED: {
    label: 'Supported',
    upperLabel: 'SUPPORTED',
    className: 'is-supported',
    icon: '/assets/icons/verdict-supported.png',
  },
  CONTRADICTED: {
    label: 'Contradicted',
    upperLabel: 'CONTRADICTED',
    className: 'is-contradicted',
    icon: '/assets/icons/verdict-contradicted.png',
  },
  INSUFFICIENT_EVIDENCE: {
    label: 'Insufficient Evidence',
    upperLabel: 'INSUFFICIENT EVIDENCE',
    className: 'is-insufficient',
    icon: '/assets/icons/verdict-insufficient.png',
  },
};

export function buildCanonicalCheckUrl(publicId) {
  if (!publicId) {
    return null;
  }
  const baseUrl = window.location.port === '5500' ? API_BASE_URL : window.location.origin;
  return `${baseUrl}/checks/${encodeURIComponent(publicId)}`;
}

export function formatDateTimeLabel(isoTimestamp, { allowNowFallback = false } = {}) {
  let date = null;
  if (isoTimestamp) {
    const parsed = new Date(isoTimestamp);
    if (!Number.isNaN(parsed.getTime())) {
      date = parsed;
    }
  }
  if (!date) {
    if (!allowNowFallback) {
      return 'Timestamp unavailable';
    }
    date = new Date();
  }
  const formatted = date.toLocaleString('en-US', {
    timeZone: 'Asia/Manila',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
  return `${formatted} PHT`;
}

export function formatClipboardSummary(record, canonicalUrl) {
  const verdictInfo = VERDICT_META[record.verdict] || VERDICT_META.INSUFFICIENT_EVIDENCE;
  const checkedAt = formatDateTimeLabel(record.created_at);
  const urlLine = canonicalUrl || `${window.location.origin}/ (public link unavailable)`;

  return [
    'TAMA RAW - CLAIM VERIFICATION',
    '',
    `Claim: ${record.claim}`,
    '',
    `Verdict: ${verdictInfo.label}`,
    '',
    'Summary:',
    record.summary,
    '',
    `Checked on: ${checkedAt}`,
    '',
    'View full result:',
    urlLine,
    '',
    'This result reflects the evidence available at the time of checking.',
  ].join('\n');
}

function buildShareCardNode(record, canonicalUrl) {
  const verdictInfo = VERDICT_META[record.verdict] || VERDICT_META.INSUFFICIENT_EVIDENCE;
  const root = document.createElement('article');
  root.className = `share-card-export ${verdictInfo.className}`;
  root.setAttribute('aria-hidden', 'true');

  const header = document.createElement('header');
  header.className = 'share-card-header';

  const brand = document.createElement('div');
  brand.className = 'share-card-brand';

  const logo = document.createElement('img');
  logo.src = '/assets/brand-mark.png';
  logo.alt = 'TAMA RAW?';

  const brandText = document.createElement('div');
  const brandTitle = document.createElement('strong');
  brandTitle.textContent = 'TAMA RAW?';
  const brandTagline = document.createElement('span');
  brandTagline.textContent = 'Before you share, verify.';
  brandText.append(brandTitle, brandTagline);
  brand.append(logo, brandText);

  const dateBadge = document.createElement('div');
  dateBadge.className = 'share-card-date';
  const dateLabel = document.createElement('span');
  dateLabel.textContent = 'CHECKED ON';
  const dateValue = document.createElement('strong');
  dateValue.textContent = formatDateTimeLabel(record.created_at);
  dateBadge.append(dateLabel, dateValue);

  header.append(brand, dateBadge);

  const claimBox = document.createElement('section');
  claimBox.className = 'share-card-claim';
  const claimEyebrow = document.createElement('span');
  claimEyebrow.className = 'share-card-eyebrow';
  claimEyebrow.textContent = 'CLAIM CHECKED';
  const claimText = document.createElement('p');
  claimText.textContent = `“${record.claim}”`;
  claimBox.append(claimEyebrow, claimText);

  const verdictBox = document.createElement('section');
  verdictBox.className = 'share-card-verdict';
  const verdictIcon = document.createElement('img');
  verdictIcon.src = verdictInfo.icon;
  verdictIcon.alt = verdictInfo.label;

  const verdictCopy = document.createElement('div');
  const verdictEyebrow = document.createElement('span');
  verdictEyebrow.className = 'share-card-eyebrow';
  verdictEyebrow.textContent = 'VERDICT';
  const verdictTitle = document.createElement('h2');
  verdictTitle.textContent = verdictInfo.upperLabel;
  const verdictSummary = document.createElement('p');
  verdictSummary.textContent = record.summary;
  verdictCopy.append(verdictEyebrow, verdictTitle, verdictSummary);
  verdictBox.append(verdictIcon, verdictCopy);

  const footer = document.createElement('footer');
  footer.className = 'share-card-footer';
  const urlLine = document.createElement('p');
  urlLine.className = 'share-card-url';
  urlLine.textContent = canonicalUrl || window.location.origin;

  const disclaimer = document.createElement('p');
  disclaimer.className = 'share-card-disclaimer';
  disclaimer.textContent =
    'TAMA RAW? helps you evaluate information; it is not the final authority. For safety decisions, always consult PAGASA, PHIVOLCS, NDRRMC, or your local government unit.';

  footer.append(urlLine, disclaimer);
  root.append(header, claimBox, verdictBox, footer);
  return root;
}

async function waitForImages(container) {
  const images = [...container.querySelectorAll('img')];
  await Promise.all(
    images.map(
      img =>
        new Promise(resolve => {
          if (img.complete) {
            resolve();
            return;
          }
          img.addEventListener('load', resolve, { once: true });
          img.addEventListener('error', resolve, { once: true });
        }),
    ),
  );
}

function triggerCanvasDownload(canvas, filename) {
  return new Promise((resolve, reject) => {
    const finish = url => {
      const link = document.createElement('a');
      link.download = filename;
      link.href = url;
      document.body.append(link);
      link.click();
      link.remove();
      resolve();
    };

    if (typeof canvas.toBlob === 'function') {
      canvas.toBlob(blob => {
        if (!blob) {
          reject(new Error('Could not encode PNG image.'));
          return;
        }
        const objectUrl = URL.createObjectURL(blob);
        finish(objectUrl);
        setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      }, 'image/png');
      return;
    }

    finish(canvas.toDataURL('image/png'));
  });
}

export async function exportShareCardPng(record, canonicalUrl) {
  if (typeof window.html2canvas !== 'function') {
    throw new Error('Image export library is not loaded.');
  }

  const card = buildShareCardNode(record, canonicalUrl);
  document.body.append(card);

  try {
    await waitForImages(card);
    if (document.fonts && document.fonts.ready) {
      await document.fonts.ready;
    }
    const canvas = await window.html2canvas(card, {
      backgroundColor: '#f8f7f3',
      scale: 2,
      useCORS: true,
      logging: false,
    });
    const shortId = record.public_id ? record.public_id.slice(0, 8) : 'result';
    await triggerCanvasDownload(canvas, `tama-raw-check-${shortId}.png`);
  } finally {
    card.remove();
  }
}
