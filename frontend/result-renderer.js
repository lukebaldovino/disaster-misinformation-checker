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

const $ = selector => document.querySelector(selector);

function addMetadata(container, label, value) {
  if (value === null || value === undefined || value === '') return;
  const item = document.createElement('span');
  item.textContent = `${label}: ${value}`;
  container.append(item);
}

function safeHttpUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null;
  } catch {
    return null;
  }
}

function renderEvidence(evidence) {
  const section = $('#supporting-sources');
  const list = $('#evidence-list');
  list.replaceChildren();
  section.hidden = false;

  if (!evidence.length) {
    const empty = document.createElement('p');
    empty.className = 'empty-evidence';
    empty.textContent = 'No usable evidence was retrieved for this claim.';
    list.append(empty);
    return;
  }

  evidence.forEach((item, index) => {
    const card = document.createElement('article');
    card.className = 'evidence-card';

    const heading = document.createElement('h3');
    heading.textContent = item.title || `Evidence ${index + 1}`;
    card.append(heading);

    const category = document.createElement('span');
    category.className = 'evidence-category';
    category.textContent = item.sourceType === 'live_web'
      ? 'Live web source'
      : 'Knowledge base source';
    card.append(category);

    const metadata = document.createElement('p');
    metadata.className = 'evidence-metadata';
    addMetadata(metadata, 'Source', item.source);
    addMetadata(metadata, 'Date', item.date);
    addMetadata(metadata, 'Page', item.page);
    if (!metadata.childElementCount) metadata.textContent = 'Source metadata not provided.';
    card.append(metadata);

    const text = document.createElement('p');
    text.className = 'evidence-text';
    text.textContent = item.text;
    card.append(text);

    const sourceUrl = safeHttpUrl(item.url);
    if (sourceUrl) {
      const link = document.createElement('a');
      link.href = sourceUrl;
      link.target = '_blank';
      link.rel = 'noreferrer';
      link.textContent = 'Open source';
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
  );
  verdictBox.classList.add(verdict.className);
  $('#result-claim').textContent = `“${assessment.claim}”`;
  $('#result-title').textContent = verdict.label;
  $('#verdict-copy').textContent = assessment.explanation;
  $('#result-explanation').textContent = assessment.explanation;
  $('#verdict-image').src = verdict.image;
  $('#verdict-image').alt = verdict.alt;
  $('#claim-type').textContent = 'CLAIM SUBMITTED';
  $('#claim-source').textContent = 'Source of claim: Claim text submitted';
  $('#claim-checked-time').textContent = `Checked on ${new Date().toLocaleString()}`;
  $('#evidence-strength').hidden = assessment.evidence.length === 0;
  const sourceLabel = assessment.evidence.length === 1 ? 'source' : 'sources';
  $('#evidence-strength small').textContent =
    `Evidence available - ${assessment.evidence.length} ${sourceLabel}`;
  $('#evacuation-warning').hidden = false;
  $('#why-card').hidden = false;
  renderEvidence(assessment.evidence);
  $('#result-view').hidden = false;
}
