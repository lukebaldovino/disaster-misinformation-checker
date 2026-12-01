import { formatDateTimeLabel } from './share-card.js';

const VERDICTS = {
  SUPPORTED: {
    label: 'Supported',
    className: 'verdict-supported',
    image: '/assets/icons/verdict-supported.png',
    alt: 'Supported',
  },
  CONTRADICTED: {
    label: 'Contradicted',
    className: 'verdict-contradicted',
    image: '/assets/icons/verdict-contradicted.png',
    alt: 'Contradicted',
  },
  INSUFFICIENT_EVIDENCE: {
    label: 'Insufficient Evidence',
    className: 'verdict-insufficient',
    image: '/assets/icons/verdict-insufficient.png',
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

const CLASSIFICATION_BADGES = {
  RELEVANT: { label: 'Claim-Specific', className: 'relevance-badge-relevant' },
  SCIENTIFIC_CONTEXT: { label: 'Scientific Context', className: 'relevance-badge-scientific' },
  CONTEXTUAL: { label: 'Contextual', className: 'relevance-badge-contextual' },
  OUTDATED: { label: 'Outdated', className: 'relevance-badge-outdated' },
  UNRELATED: { label: 'Unrelated', className: 'relevance-badge-unrelated' },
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

  summaryEl.textContent = strength?.summary || 'None · 0 relevant sources';
  box.hidden = false;
}

function renderEvidenceOverview({
  sourcesRetrieved,
  relevantSources,
  scientificContextSources = 0,
  strength,
}) {
  const overview = $('#evidence-overview');
  const retrievedEl = $('#overview-retrieved');
  const relevantEl = $('#overview-relevant');
  const scientificEl = $('#overview-scientific');
  const strengthEl = $('#overview-strength');

  const retrieved = Number(sourcesRetrieved ?? 0);
  const relevant = Number(relevantSources ?? 0);
  const scientific = Number(scientificContextSources ?? 0);

  retrievedEl.textContent = `${retrieved} ${retrieved === 1 ? 'source' : 'sources'} retrieved`;
  relevantEl.textContent = `${relevant} claim-specific ${relevant === 1 ? 'source' : 'sources'}`;
  relevantEl.classList.toggle('is-positive', relevant > 0);
  relevantEl.classList.toggle('is-none', relevant === 0 && scientific === 0);
  if (scientificEl) {
    scientificEl.hidden = scientific <= 0;
    scientificEl.textContent = `${scientific} scientific context ${scientific === 1 ? 'source' : 'sources'}`;
  }
  strengthEl.textContent = `Evidence strength: ${strength?.label || 'None'}`;

  overview.hidden = false;
}

function buildSourceCard(item) {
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
  subtitle.textContent = item.date ? `${item.subtitle} · ${item.date}` : item.subtitle;

  meta.append(heading, subtitle);

  const badges = document.createElement('div');
  badges.className = 'source-badges';

  const classificationInfo = CLASSIFICATION_BADGES[item.classification];
  if (classificationInfo || item.classification_label) {
    const relevanceBadge = document.createElement('span');
    relevanceBadge.className = `source-badge ${classificationInfo?.className || 'relevance-badge-contextual'}`;
    relevanceBadge.textContent = item.classification_label || classificationInfo.label;
    badges.append(relevanceBadge);
  }

  const badge = document.createElement('span');
  const badgeTone = BADGE_CLASSES[item.source_type] || 'source-badge-other';
  badge.className = `source-badge ${badgeTone}`;
  badge.textContent = item.source_type_label;
  badges.append(badge);

  header.append(meta, badges);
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

  return card;
}

function renderSources(sources, { relevantSources = 0, scientificContextSources = 0 } = {}) {
  const section = $('#supporting-sources');
  const list = $('#evidence-list');
  list.replaceChildren();
  section.hidden = false;

  const primarySources = sources.filter(item => item.classification !== 'UNRELATED');
  const unrelatedSources = sources.filter(item => item.classification === 'UNRELATED');

  if (!primarySources.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-evidence';
    empty.textContent =
      'No relevant or contextual sources were found for this claim. Check PAGASA, PHIVOLCS, or NDRRMC directly for live updates.';
    list.append(empty);
  } else {
    if (relevantSources === 0) {
      const notice = document.createElement('p');
      notice.className = 'empty-evidence';
      notice.textContent = scientificContextSources > 0
        ? 'No claim-specific confirmation or official warning was found for this event, but the scientific context sources below help evaluate its underlying premise.'
        : 'None of the retrieved sources directly confirm or refute this claim. The items below are background context or outdated records only.';
      list.append(notice);
    }
    primarySources.forEach(item => {
      list.append(buildSourceCard(item));
    });
  }

  if (unrelatedSources.length) {
    const details = document.createElement('details');
    details.className = 'unrelated-sources-toggle';

    const summary = document.createElement('summary');
    const noun = unrelatedSources.length === 1 ? 'source' : 'sources';
    summary.textContent = `View ${unrelatedSources.length} unrelated retrieved ${noun}`;

    const nestedList = document.createElement('div');
    nestedList.className = 'unrelated-sources-list';
    unrelatedSources.forEach(item => {
      nestedList.append(buildSourceCard(item));
    });

    details.append(summary, nestedList);
    list.append(details);
  }
}

function applyVerdictHeader({ claim, verdictKey, summary, checkedAt, allowNowFallback = false }) {
  const verdict = VERDICTS[verdictKey] || VERDICTS.INSUFFICIENT_EVIDENCE;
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
  $('#result-claim').textContent = `“${claim}”`;
  $('#result-title').textContent = verdict.label;
  $('#verdict-copy').textContent = summary;
  $('#verdict-image').src = verdict.image;
  $('#verdict-image').alt = verdict.alt;
  $('#claim-type').textContent = 'CLAIM SUBMITTED';
  $('#claim-source').textContent = 'Source of claim: Claim text submitted';
  const timeLabel = formatDateTimeLabel(checkedAt, { allowNowFallback });
  $('#claim-checked-time').textContent =
    timeLabel === 'Timestamp unavailable'
      ? 'Checked time unavailable'
      : `Checked on ${timeLabel}`;
}

function resetSharePanelState({ publicId }) {
  const sharePanel = $('#share-panel');
  const shareBtn = $('#share-result');
  const copyBtn = $('#copy-verdict');
  const saveBtn = $('#save-result');
  const statusEl = $('#share-status');

  sharePanel.hidden = false;
  copyBtn.textContent = 'Copy verdict summary';
  shareBtn.textContent = 'Share result link';
  saveBtn.textContent = 'Save as image';
  saveBtn.disabled = false;

  if (!publicId) {
    shareBtn.disabled = true;
    statusEl.textContent =
      'A permanent share link could not be saved right now, but you can still copy or download this result.';
  } else {
    shareBtn.disabled = false;
    statusEl.textContent = '';
  }
}

export function renderAssessment(assessment) {
  $('#unavailable-view').hidden = true;
  $('.result-layout').hidden = false;

  applyVerdictHeader({
    claim: assessment.claim,
    verdictKey: assessment.verdict,
    summary: assessment.verdict_summary || assessment.explanation?.summary || '',
    checkedAt: assessment.verification_timestamp || assessment.created_at,
  });

  $('#result-explanation-summary').textContent = assessment.explanation?.summary || '';
  $('#result-explanation-assessment').textContent = assessment.explanation?.evidence_assessment || '';
  $('#result-explanation-limitation').textContent = assessment.explanation?.limitation || '';
  $('#explanation-assessment-block').hidden = false;
  $('#explanation-limitation-block').hidden = false;

  renderEvidenceStrength(assessment.evidence_strength);
  renderEvidenceOverview({
    sourcesRetrieved: assessment.sources_retrieved,
    relevantSources: assessment.relevant_sources,
    scientificContextSources: assessment.scientific_context_sources,
    strength: assessment.evidence_strength,
  });
  $('#evacuation-warning').hidden = false;
  $('#why-card').hidden = false;
  renderComparison(assessment.comparison);
  renderSources(assessment.sources, {
    relevantSources: assessment.relevant_sources,
    scientificContextSources: assessment.scientific_context_sources,
  });
  resetSharePanelState({ publicId: assessment.public_id });
  $('#result-view').hidden = false;
}

export function renderPublicCheck(record) {
  $('#unavailable-view').hidden = true;
  $('.result-layout').hidden = false;

  applyVerdictHeader({
    claim: record.claim,
    verdictKey: record.verdict,
    summary: record.summary,
    checkedAt: record.created_at,
  });

  $('#evidence-strength').hidden = true;
  $('#evidence-overview').hidden = true;
  $('#evacuation-warning').hidden = false;
  $('#why-card').hidden = true;
  $('#claim-comparison').hidden = true;
  $('#supporting-sources').hidden = true;
  resetSharePanelState({ publicId: record.public_id });
  $('#result-view').hidden = false;
}

export function renderUnavailableCheck({
  title = 'Verification result unavailable',
  message = 'This shared result may have expired after 30 days, or the link is invalid.',
} = {}) {
  $('.result-layout').hidden = true;
  $('#unavailable-title').textContent = title;
  $('#unavailable-message').textContent = message;
  $('#unavailable-view').hidden = false;
  $('#result-view').hidden = false;
}

export function renderRejection(rejection) {
  $('#unavailable-view').hidden = true;
  $('.result-layout').hidden = false;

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
  $('#result-explanation-summary').textContent = rejection.explanation;
  $('#explanation-assessment-block').hidden = true;
  $('#explanation-limitation-block').hidden = true;
  $('#verdict-image').src = '/assets/icons/verdict-insufficient.png';
  $('#verdict-image').alt = 'Unrelated submission';
  $('#claim-type').textContent = 'SUBMISSION NOT CHECKED';
  $('#claim-source').textContent = 'Source of claim: Claim text submitted';
  $('#claim-checked-time').textContent =
    `Checked on ${formatDateTimeLabel(null, { allowNowFallback: true })}`;
  $('#evidence-strength').hidden = true;
  $('#evidence-overview').hidden = true;
  $('#evacuation-warning').hidden = true;
  $('#why-card').hidden = false;
  $('#claim-comparison').hidden = true;
  $('#supporting-sources').hidden = true;
  $('#share-panel').hidden = true;
  $('#result-view').hidden = false;
}
