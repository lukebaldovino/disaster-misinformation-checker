const VERDICTS = {
  SUPPORTED: {
    label: 'Supported',
    className: 'verdict-supported',
    image: 'assets/icons/verdict-supported.png',
    alt: 'Supported',
  },
  CONTRADICTED: {
    label: 'Contradicted',
    className: 'verdict-contradicted',
    image: 'assets/icons/verdict-contradicted.png',
    alt: 'Contradicted',
  },
  INSUFFICIENT_EVIDENCE: {
    label: 'Insufficient Evidence',
    className: 'verdict-insufficient',
    image: 'assets/icons/verdict-insufficient.png',
    alt: 'Insufficient evidence',
  },
};

const BADGE_CLASSES = {
  official_agency: 'source-badge-official',
  lgu: 'source-badge-official',
  news: 'source-badge-news',
  social_media: 'source-badge-social',
  other: 'source-badge-other',
};

const $ = selector => document.querySelector(selector);

function safeHttpUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null;
  } catch {
    return null;
  }
}

function createExternalLinkIcon() {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');

  const arrow = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  arrow.setAttribute('d', 'M14 4h6v6m0-6-9 9');

  const box = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  box.setAttribute('d', 'M18 13v5a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h5');

  svg.append(arrow, box);
  return svg;
}

function renderComparison(comparison) {
  const container = $('#claim-comparison');
  const claimList = $('#claim-points');
  const sourceList = $('#source-points');
  claimList.replaceChildren();
  sourceList.replaceChildren();

  const claimPoints = Array.isArray(comparison?.claim_points) ? comparison.claim_points : [];
  const sourcePoints = Array.isArray(comparison?.source_points) ? comparison.source_points : [];

  if (!claimPoints.length || !sourcePoints.length) {
    container.hidden = true;
    return;
  }

  claimPoints.forEach(point => {
    const li = document.createElement('li');
    li.textContent = point;
    claimList.append(li);
  });

  sourcePoints.forEach(point => {
    const li = document.createElement('li');
    li.textContent = point;
    sourceList.append(li);
  });

  container.hidden = false;
}

function renderEvidenceStrength(strength) {
  const box = $('#evidence-strength');
  const barsContainer = box.querySelector('b');
  const summaryEl = box.querySelector('small');
  const activeBars = Math.max(0, Math.min(4, Number(strength?.bars ?? 0)));

  [...barsContainer.querySelectorAll('i')].forEach((bar, index) => {
    bar.classList.toggle('is-active', index < activeBars);
  });

  summaryEl.textContent = strength?.summary || 'None · 0 sources';
  box.hidden = false;
}

function renderSources(sources) {
  const section = $('#supporting-sources');
  const list = $('#evidence-list');
  list.replaceChildren();
  section.hidden = false;

  if (!sources.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-evidence';
    empty.textContent =
      'No relevant sources were found for this claim. Check PAGASA, PHIVOLCS, or NDRRMC directly for live updates.';
    list.append(empty);
    return;
  }

  sources.forEach(item => {
    const card = document.createElement('article');
    card.className = 'source-card';

    const header = document.createElement('div');
    header.className = 'source-card-header';

    const meta = document.createElement('div');
    meta.className = 'source-card-meta';

    const heading = document.createElement('h3');
    heading.className = 'source-card-title';
    heading.textContent = item.title || item.source_name || 'Untitled source';

    const subtitle = document.createElement('p');
    subtitle.className = 'source-card-subtitle';
    subtitle.textContent = item.subtitle;

    meta.append(heading, subtitle);

    const badge = document.createElement('span');
    const badgeTone = BADGE_CLASSES[item.source_type] || 'source-badge-other';
    badge.className = `source-badge ${badgeTone}`;
    badge.textContent = item.source_type_label;

    header.append(meta, badge);
    card.append(header);

    const sourceUrl = safeHttpUrl(item.url);
    if (sourceUrl) {
      const link = document.createElement('a');
      link.className = 'source-open-link';
      link.href = sourceUrl;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.append(createExternalLinkIcon(), document.createTextNode('Open source'));
      card.append(link);
    } else {
      const unavailable = document.createElement('span');
      unavailable.className = 'source-unavailable';
      unavailable.textContent = 'Source link unavailable';
      card.append(unavailable);
    }

    list.append(card);
  });
}

export function renderAssessment(assessment) {
  const verdict = VERDICTS[assessment.verdict];
  const verdictBox = $('#verdict-box');
  verdictBox.classList.remove(
    'verdict-supported',
    'verdict-contradicted',
    'verdict-insufficient',
    'verdict-unrelated',
  );
  verdictBox.classList.add(verdict.className);
  const eyebrow = verdictBox.querySelector('.eyebrow');
  if (eyebrow) {
    eyebrow.textContent = 'VERDICT';
  }
  $('#result-claim').textContent = `“${assessment.claim}”`;
  $('#result-title').textContent = verdict.label;
  $('#verdict-copy').textContent = assessment.verdict_summary || assessment.explanation;
  $('#result-explanation').textContent = assessment.explanation;
  $('#verdict-image').src = verdict.image;
  $('#verdict-image').alt = verdict.alt;
  $('#claim-type').textContent = 'CLAIM SUBMITTED';
  $('#claim-source').textContent = 'Source of claim: Claim text submitted';
  $('#claim-checked-time').textContent = `Checked on ${new Date().toLocaleString()}`;
  renderEvidenceStrength(assessment.evidence_strength);
  $('#evacuation-warning').hidden = false;
  $('#why-card').hidden = false;
  renderComparison(assessment.comparison);
  renderSources(assessment.sources);
  $('#result-view').hidden = false;
}

export function renderRejection(rejection) {
  const verdictBox = $('#verdict-box');
  verdictBox.classList.remove(
    'verdict-supported',
    'verdict-contradicted',
    'verdict-insufficient',
  );
  verdictBox.classList.add('verdict-unrelated');
  const eyebrow = verdictBox.querySelector('.eyebrow');
  if (eyebrow) {
    eyebrow.textContent = 'SCOPE CHECK';
  }
  $('#result-claim').textContent = `“${rejection.claim}”`;
  $('#result-title').textContent = 'UNRELATED';
  $('#verdict-copy').textContent = rejection.title;
  $('#result-explanation').textContent = rejection.explanation;
  $('#verdict-image').src = 'assets/icons/verdict-insufficient.png';
  $('#verdict-image').alt = 'Unrelated submission';
  $('#claim-type').textContent = 'SUBMISSION NOT CHECKED';
  $('#claim-source').textContent = 'Source of claim: Claim text submitted';
  $('#claim-checked-time').textContent = `Checked on ${new Date().toLocaleString()}`;
  $('#evidence-strength').hidden = true;
  $('#evacuation-warning').hidden = true;
  $('#why-card').hidden = false;
  $('#claim-comparison').hidden = true;
  $('#supporting-sources').hidden = true;
  $('#result-view').hidden = false;
}
