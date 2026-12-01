import { checkClaimStream, fetchPublicCheck, ApiError } from './api.js';
import { initLatestChecks } from './latest-checks.js';
import {
  renderAssessment,
  renderPublicCheck,
  renderRejection,
  renderUnavailableCheck,
} from './result-renderer.js';
import {
  buildCanonicalCheckUrl,
  exportShareCardPng,
  formatClipboardSummary,
} from './share-card.js';

const CHECKLIST_STORAGE_KEY = 'tamaraw.gobag.checklist.v1';
const THEME_STORAGE_KEY = 'tamaraw.theme.v1';
const THEME_COLORS = {
  light: '#f8f7f3',
  dark: '#0b1720',
};

const CHECKLIST_ITEMS = {
  'drinking-water': { id: 'drinking-water', label: 'Drinking water' },
  'ready-to-eat-food': { id: 'ready-to-eat-food', label: 'Ready-to-eat food' },
  'first-aid-kit': { id: 'first-aid-kit', label: 'First-aid kit' },
  'flashlight-batteries': { id: 'flashlight-batteries', label: 'Flashlight and batteries' },
  radio: { id: 'radio', label: 'Radio' },
  'important-documents': { id: 'important-documents', label: 'Important documents' },
  medicines: { id: 'medicines', label: 'Medicines' },
  'whistle-cash': { id: 'whistle-cash', label: 'Whistle and cash' },
  whistle: { id: 'whistle', label: 'Whistle' },
  'cash-sturdy-shoes': { id: 'cash-sturdy-shoes', label: 'Cash and sturdy shoes' },
  'n95-masks': { id: 'n95-masks', label: 'N95 or dust masks' },
  'goggles-eye-protection': { id: 'goggles-eye-protection', label: 'Goggles or eye protection' },
  'medicines-cash': { id: 'medicines-cash', label: 'Medicines and cash' },
};

const VALID_CHECKLIST_ITEM_IDS = new Set(Object.keys(CHECKLIST_ITEMS));

const hazardData = {
  // Add a URL to `creditUrl` for any hazard below to turn its credit text into a clickable link.
  typhoon: { title: 'What to know about typhoons', desc: 'A typhoon brings strong winds, heavy rain, floods, and storm surge. Warnings are issued by PAGASA and updated through the day, so read the latest bulletin, not a screenshot of an old one.', scale: 'Wind signal ladder', rows: [['Signal 1', 'Minimal to minor threat', 'mint'], ['Signal 2', 'Minor to moderate threat', 'yellow'], ['Signal 3', 'Moderate to significant threat', 'peach'], ['Signal 4', 'Significant to extreme threat', 'pink'], ['Signal 5', 'Extreme threat to life and property', 'red']], ref: 'Read the full definitions on PAGASA', url: 'https://www.pagasa.dost.gov.ph/learning-tools/tropical-cyclone-wind-signal', image: 'Typhoon track map or infographic', imageSrc: '/assets/infogprahics/Typhoon-signals.jpg', imageAlt: 'PAGASA Tropical Cyclone Wind Signals infographic', creditText: 'Image credit: PAGASA', creditUrl: 'https://pagasa.dost.gov.ph/learning-tools/tropical-cyclone-wind-signal', tips: null, phases: [['BEFORE', 'Follow PAGASA bulletins', 'Know your barangay evacuation center', 'Charge phones and power banks', 'Prepare your go-bag and documents'], ['DURING', 'Stay indoors away from windows', 'Follow orders from your LGU', 'Avoid floodwater and fallen lines', 'Verify before you forward'], ['AFTER', 'Wait for the all-clear', 'Check on neighbors safely', 'Report damage to your LGU', 'Boil or treat water if advised']], checklist: ['drinking-water', 'ready-to-eat-food', 'first-aid-kit', 'flashlight-batteries', 'radio', 'important-documents', 'medicines', 'whistle-cash'], myth: 'Rumors we see every typhoon season', myths: ['“Signal No. 5 was raised” — screenshots of old bulletins', '“Dam gates will open at midnight” — unsigned notices', '“Classes suspended” — posts not from the DepEd or your LGU'], referrer: 'PAGASA' },
  flood: { title: 'What to know about floods', desc: 'Floods can rise quickly after heavy rain upstream. Old flood photos are often reposted as new, so check the date and place before you trust or share one.', scale: 'Rainfall warning colors', rows: [['Yellow', 'Flooding is possible in low-lying areas', 'yellow'], ['Orange', 'Flooding is threatening; be ready to leave', 'peach'], ['Red', 'Serious flooding is expected; move when instructed', 'red']], ref: 'Read the full definitions on PAGASA', url: 'https://pagasa.dost.gov.ph/', image: 'Flood-prone area or infographic', imageSrc: '/assets/infogprahics/flood-info.jpg', imageAlt: 'Flood preparedness and safety infographic', creditText: 'Image credit: DOST Philippines', creditUrl: 'https://www.facebook.com/DOSTph/posts/read-dost-pagasa-uses-color-coded-rainfall-warning-such-as-yellow-orange-and-red/1135038928804639/', tips: [['Check the date', 'Look for the original post time. Many viral flood photos come from past typhoons.'], ['Check the place', 'Match landmarks and signs to the area named in the caption.'], ['Check your LGU', 'Evacuation orders come from your local government, not forwarded images.']], phases: [['BEFORE', 'Know if your area is flood-prone', 'Know your barangay evacuation center', 'Move valuables and documents up high', 'Charge phones and power banks'], ['DURING', 'Move to higher ground early', 'Never wade or drive through floodwater', 'Turn off power if water enters', 'Follow local evacuation instructions'], ['AFTER', 'Return only when your LGU says it is safe', 'Avoid contact with floodwater', 'Clean and disinfect the house', 'Watch for illness and report it']], checklist: ['drinking-water', 'ready-to-eat-food', 'first-aid-kit', 'flashlight-batteries', 'radio', 'important-documents', 'medicines', 'whistle-cash'], myth: 'Rumors we see after heavy rain', myths: ['Old flood photos reposted as today’s', '“The whole city is evacuating” — posts with no LGU source', 'Unsigned dam or evacuation notices'], referrer: 'PAGASA' },
  earthquake: { title: 'What to know about earthquakes', desc: 'Earthquakes strike without warning and cannot be predicted. Any post that names a date and time for a “big one” is false. PHIVOLCS reports each event after it happens.', scale: 'Intensity scale', rows: [['Intensity I–III', 'Barely felt to weak shaking', 'mint'], ['Intensity IV–V', 'Moderately strong to strong; objects move', 'yellow'], ['Intensity VI–VII', 'Very strong to destructive; damage likely', 'pink'], ['Intensity VIII+', 'Very destructive to devastating', 'red']], ref: 'Read the full definitions on PHIVOLCS', url: 'https://www.phivolcs.dost.gov.ph/', image: 'Latest earthquake map or infographic', imageSrc: '/assets/infogprahics/earthquake-info.jpg', imageAlt: 'Earthquake preparedness and safety infographic', creditText: 'Image credit: USPF', creditUrl: 'https://www.facebook.com/uspfofficialpage/posts/as-we-continue-to-experience-aftershocks-the-university-of-southern-philippines/1199793802197203/', tips: [['Magnitude', 'One number for the energy released at the source. Every earthquake has a single magnitude.'], ['Intensity', 'How strongly shaking is felt in a specific place. It differs from city to city.'], ['Predictions', 'No agency can say when an earthquake will strike. “It will happen tomorrow” posts are false.']], phases: [['BEFORE', 'Check MGB hazard maps for your area', 'Know the nearest safe evacuation route', 'Do not build or dig at the foot of slopes', 'Agree on a family meeting place'], ['DURING', 'Drop, cover and hold on', 'Stay away from windows and glass', 'If outside, move to an open area', 'If near the coast, move to high ground if shaking is strong or long'], ['AFTER', 'Expect aftershocks', 'Check yourself and others for injury', 'Check for gas, power and structural damage', 'Follow PHIVOLCS and LGU advisories']], checklist: ['drinking-water', 'radio', 'first-aid-kit', 'flashlight-batteries', 'whistle', 'important-documents', 'medicines', 'cash-sturdy-shoes'], myth: 'Rumors we see after an earthquake', myths: ['Landslide photos from other countries labeled as local', '“Entire barangay buried” — posts with no LGU source', '“Evacuate now” notices with no signature or office'], referrer: 'PHIVOLCS' },
  volcano: { title: 'What to know about volcanoes', desc: 'Volcano alert levels are set by PHIVOLCS and can change as activity changes. Always read the current alert level and danger-zone guidance for your volcano.', scale: 'Alert levels', rows: [['Level 0', 'Normal', 'mint'], ['Level 1', 'Abnormal, low-level unrest', 'lime'], ['Level 2', 'Moderate unrest', 'yellow'], ['Level 3', 'Relatively high unrest', 'peach'], ['Level 4', 'Hazardous eruption is imminent', 'pink'], ['Level 5', 'Hazardous eruption is underway', 'red']], ref: 'Read the full alert level definitions on PHIVOLCS', url: 'https://www.phivolcs.dost.gov.ph/', image: 'Volcano danger-zone map', imageSrc: '/assets/infogprahics/volcano-map.png', imageAlt: 'Active volcanoes and danger-zone map', creditText: 'Image credit: PHIVOLCS', creditUrl: 'https://www.phivolcs.dost.gov.ph/wp-content/uploads/vault/images/volcano/volcanoes-of-the-philippines-updated2016_png.png', tips: [['Ashfall', 'Can harm lungs and eyes, collapse roofs and disrupt flights. Cover nose and mouth.'], ['Lahar', 'Volcanic mud flows that follow rivers, even long after an eruption, especially in heavy rain.'], ['Pyroclastic flows', 'Fast, extremely hot flows. Stay out of the danger zone set by PHIVOLCS.']], phases: [['BEFORE', 'Know your volcano and its danger zone', 'Know the evacuation route and center', 'Prepare masks and eye protection', 'Follow the PHIVOLCS alert level'], ['DURING', 'Evacuate when ordered, do not wait', 'Wear a mask and eye protection in ashfall', 'Stay out of river channels', 'Keep windows and doors closed'], ['AFTER', 'Return only when authorities allow', 'Avoid sweeping ash dry, wet it first', 'Clear ash from roofs safely', 'Keep following PHIVOLCS bulletins']], checklist: ['n95-masks', 'goggles-eye-protection', 'drinking-water', 'first-aid-kit', 'flashlight-batteries', 'radio', 'important-documents', 'medicines-cash'], myth: 'Rumors we see during unrest', myths: ['“Alert Level 5 raised” — screenshots of old bulletins', 'AI-generated eruption photos', '“Explosion in 2 hours” — posts naming exact times'], referrer: 'PHIVOLCS' },
  landslide: { title: 'What to know about landslides', desc: 'Landslides often follow days of heavy rain or a strong earthquake, and can happen with little warning. Learn the signs and whether your home sits on a risky slope.', scale: 'Warning signs to watch for', rows: [['Ground', 'New cracks or unusual movement', 'yellow'], ['Trees and poles', 'Leaning or shifting', 'peach'], ['Water', 'Muddy streams, or springs that suddenly appear or dry', 'pink'], ['Sound', 'Rumbling or cracking from the slope', 'red']], ref: 'See landslide hazard maps from MGB', url: 'https://mgb.gov.ph/', image: 'Landslide susceptibility map', imageSrc: '/assets/infogprahics/landslide-info.jpg', imageAlt: 'Landslide warning signs and preparedness infographic', creditText: 'Image credit: DOH', creditUrl: 'https://www.facebook.com/DOHgovPH/posts/doh-maging-alerto-sa-banta-ng-landslide-dahil-sa-bagyong-pilandok-at-habagat-det/1556851203148313/', tips: [['Steep slopes', 'Homes at the foot or edge of a steep slope are most exposed after long rain.'], ['Cut or stripped land', 'Slopes cut for roads or houses, or stripped of trees, hold less soil.'], ['After long rain', 'Soil stays unstable for hours or days after the rain stops. Do not return early.']], phases: [['BEFORE', 'Know if your home is near a steep slope', 'Keep an evacuation route in mind', 'Watch for cracks after long rain', 'Follow local warnings'], ['DURING', 'Leave at signs of movement, do not wait', 'Move sideways away from the path, not downhill', 'Avoid river valleys and gullies', 'Follow barangay evacuation orders'], ['AFTER', 'Stay away from the slide area', 'Watch for more slides and flooding', 'Report broken utilities to your LGU', 'Seek first aid for anyone hurt']], checklist: ['drinking-water', 'first-aid-kit', 'flashlight-batteries', 'radio', 'important-documents', 'medicines', 'whistle', 'cash-sturdy-shoes'], myth: 'Landslide rumors to check', myths: ['Photos from another country labeled as local', '“Entire barangay buried” — posts with no LGU source', 'Evacuation notices without a source or signature'], referrer: 'MGB' }
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const modeButtons = $$('.claim-tab');
const claimInput = $('#claim-input');
modeButtons.forEach(button => button.addEventListener('click', () => {
  modeButtons.forEach(tab => { const selected = tab === button; tab.classList.toggle('selected', selected); tab.setAttribute('aria-selected', selected); });
  claimInput.focus();
}));
$$('.example-chip').forEach(chip => chip.addEventListener('click', () => { claimInput.value = chip.textContent; claimInput.focus(); }));

const DEFAULT_STAGE_DETAILS = {
  reading_claim: 'Validating claim length, safety, and disaster relevance',
  gathering_evidence: 'Searching PAGASA, PHIVOLCS, NDRRMC, and live web sources',
  analyzing_evidence: 'Evaluating retrieved sources with Gemini AI',
  preparing_verdict: 'Formatting verdict, comparison, and supporting evidence',
};
let activeAbortController = null;
let routeAbortController = null;
let lastSubmittedClaim = '';
let currentStage = 'reading_claim';
let currentShareRecord = null;
let latestChecksController = null;

function createStepIcon(state, stage) {
  if (state !== 'complete' && state !== 'failed' && state !== 'skipped') {
    return null;
  }
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 18 18');
  svg.setAttribute('aria-hidden', 'true');
  if (state === 'complete') {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'm3.5 9.5 3.2 3.2 7.8-8');
    svg.append(path);
  } else if (state === 'skipped') {
    const dash = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    dash.setAttribute('d', 'M5 9h8');
    svg.append(dash);
  } else if (stage === 'reading_claim') {
    const line1 = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    line1.setAttribute('d', 'M4.5 4.5l9 9');
    const line2 = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    line2.setAttribute('d', 'M13.5 4.5l-9 9');
    svg.append(line1, line2);
  } else {
    const line1 = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    line1.setAttribute('d', 'M9 4.5v5.5');
    const dot = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    dot.setAttribute('d', 'M9 13.2h.01');
    svg.append(line1, dot);
  }
  return svg;
}

function setStepState(stepEl, state, detail) {
  stepEl.classList.remove('is-active', 'complete', 'failed', 'skipped');
  stepEl.dataset.state = state;
  if (state === 'in_progress') {
    stepEl.classList.add('is-active');
    stepEl.setAttribute('aria-current', 'step');
  } else {
    stepEl.removeAttribute('aria-current');
    if (state === 'completed' || state === 'complete') {
      stepEl.classList.add('complete');
    } else if (state === 'failed') {
      stepEl.classList.add('failed');
    } else if (state === 'skipped') {
      stepEl.classList.add('skipped');
    }
  }

  const marker = $('.step-marker', stepEl);
  marker.replaceChildren();
  const icon = createStepIcon(state === 'completed' ? 'complete' : state, stepEl.dataset.stage);
  if (icon) {
    marker.append(icon);
  }

  const detailEl = $('.step-detail', stepEl);
  if (detailEl && typeof detail === 'string' && detail.trim()) {
    detailEl.textContent = detail;
  }
}

function resetLoadingCard() {
  currentStage = 'reading_claim';
  const badge = $('#loading-badge');
  const statusEl = $('#loading-status');
  const progressEl = $('#loading-progress');

  badge.textContent = 'Verifying Claim';
  badge.classList.remove('is-complete', 'is-failed');
  $('#loading-title').textContent = 'Checking your claim...';
  statusEl.textContent = 'Starting verification workflow...';
  statusEl.classList.remove('is-complete', 'is-failed');
  progressEl.classList.remove('is-complete', 'is-failed');
  progressEl.classList.add('is-loading');
  $('#loading-retry').hidden = false;
  $('#loading-actions').hidden = true;

  $$('#loading-steps li').forEach(stepEl => {
    const stage = stepEl.dataset.stage;
    setStepState(stepEl, 'pending', DEFAULT_STAGE_DETAILS[stage] || '');
  });
}

function updateLoadingStage(event) {
  if (!event || typeof event.stage !== 'string') {
    return;
  }
  const stepEl = $(`#loading-steps li[data-stage="${event.stage}"]`);
  if (!stepEl) {
    return;
  }
  if (event.status === 'in_progress') {
    currentStage = event.stage;
  }
  setStepState(stepEl, event.status, event.detail);

  if (typeof event.detail === 'string' && event.detail.trim()) {
    $('#loading-status').textContent = event.detail;
  }
}

function setLoadingComplete() {
  const badge = $('#loading-badge');
  const statusEl = $('#loading-status');
  const progressEl = $('#loading-progress');
  badge.textContent = 'Verification Complete';
  badge.classList.remove('is-failed');
  badge.classList.add('is-complete');
  $('#loading-title').textContent = 'Verdict ready';
  statusEl.textContent = 'All verification stages completed.';
  statusEl.classList.remove('is-failed');
  statusEl.classList.add('is-complete');
  progressEl.classList.remove('is-loading', 'is-failed');
  progressEl.classList.add('is-complete');
  $$('#loading-steps li').forEach(stepEl => {
    if (stepEl.dataset.state !== 'complete' && stepEl.dataset.state !== 'completed') {
      setStepState(stepEl, 'complete');
    }
  });
}

function setLoadingRejected(rejection) {
  const badge = $('#loading-badge');
  const statusEl = $('#loading-status');
  const progressEl = $('#loading-progress');
  const isUnsafe = rejection.reason_code === 'UNSAFE_INPUT';

  badge.textContent = isUnsafe ? 'Submission Rejected' : 'Out of Scope';
  badge.classList.remove('is-complete');
  badge.classList.add('is-failed');
  $('#loading-title').textContent = rejection.title;
  statusEl.textContent = rejection.explanation;
  statusEl.classList.remove('is-complete');
  statusEl.classList.add('is-failed');
  progressEl.classList.remove('is-loading', 'is-complete');
  progressEl.classList.add('is-failed');

  $$('#loading-steps li').forEach(stepEl => {
    if (stepEl.dataset.stage === 'reading_claim' && stepEl.dataset.state !== 'failed') {
      setStepState(stepEl, 'failed', rejection.title);
    } else if (stepEl.dataset.stage !== 'reading_claim' && stepEl.dataset.state !== 'skipped') {
      setStepState(stepEl, 'skipped', 'Skipped');
    }
  });

  if (isUnsafe) {
    $('#loading-retry').hidden = true;
    $('#loading-actions').hidden = false;
    $('#loading-cancel').focus();
  }
}

function setLoadingFailed(message, failedStage) {
  const targetStage = failedStage || currentStage || 'reading_claim';
  const badge = $('#loading-badge');
  const statusEl = $('#loading-status');
  const progressEl = $('#loading-progress');
  const stepEl = $(`#loading-steps li[data-stage="${targetStage}"]`);

  badge.textContent = 'Check Failed';
  badge.classList.remove('is-complete');
  badge.classList.add('is-failed');
  $('#loading-title').textContent = 'Could not complete check';
  statusEl.textContent = message;
  statusEl.classList.remove('is-complete');
  statusEl.classList.add('is-failed');
  progressEl.classList.remove('is-loading', 'is-complete');
  progressEl.classList.add('is-failed');

  if (stepEl) {
    setStepState(stepEl, 'failed', message);
  }

  $('#loading-retry').hidden = false;
  $('#loading-actions').hidden = false;
  $('#loading-retry').focus();
}

function closeLoadingOverlay({ focusInput = true } = {}) {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  $('#loading-overlay').hidden = true;
  $('.check-button').disabled = false;
  claimInput.disabled = false;
  if (focusInput) {
    claimInput.focus();
  }
}

async function runClaimCheck(claim) {
  lastSubmittedClaim = claim;
  $('#form-message').textContent = '';
  $('#result-view').hidden = true;
  const submitButton = $('.check-button');
  submitButton.disabled = true;
  claimInput.disabled = true;
  resetLoadingCard();
  $('#loading-overlay').hidden = false;
  $('#loading-overlay').scrollTop = 0;

  if (activeAbortController) {
    activeAbortController.abort();
  }
  const controller = new AbortController();
  activeAbortController = controller;

  try {
    const outcome = await checkClaimStream(claim, {
      onStage: updateLoadingStage,
      signal: controller.signal,
    });
    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (outcome.status === 'REJECTED') {
      setLoadingRejected(outcome);
      if (outcome.reason_code === 'UNRELATED') {
        if (!prefersReduced) {
          await new Promise(resolve => setTimeout(resolve, 280));
        }
        closeLoadingOverlay({ focusInput: false });
        renderRejection(outcome);
        $('#result-title').focus();
        $('#result-view').scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
      return;
    }

    setLoadingComplete();
    if (!prefersReduced) {
      await new Promise(resolve => setTimeout(resolve, 220));
    }
    closeLoadingOverlay({ focusInput: false });
    currentShareRecord = {
      public_id: outcome.public_id || null,
      claim: outcome.claim,
      verdict: outcome.verdict,
      summary: outcome.verdict_summary || outcome.explanation?.summary || '',
      created_at: outcome.verification_timestamp || outcome.created_at || null,
    };
    document.body.classList.remove('is-shared-result-page');
    renderAssessment(outcome);
    if (outcome.public_id && latestChecksController) {
      latestChecksController.reload({ resetOffset: false });
    }
    $('#result-title').focus();
    $('#result-view').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (error) {
    if (error && error.name === 'AbortError') {
      return;
    }
    const message = error instanceof ApiError
      ? error.message
      : 'The claim could not be checked right now. Please try again.';
    const failedStage = error instanceof ApiError ? error.stage : null;
    setLoadingFailed(message, failedStage);
  } finally {
    if (activeAbortController === controller) {
      activeAbortController = null;
    }
  }
}

$('#claim-form').addEventListener('submit', async event => {
  event.preventDefault();
  const claim = claimInput.value.trim();
  if (!claim) {
    $('#form-message').textContent = 'Enter a claim.';
    claimInput.focus();
    return;
  }
  if (claim.length < 5) {
    $('#form-message').textContent = 'Please enter at least 5 characters.';
    claimInput.focus();
    return;
  }
  if (claim.length > 1000) {
    $('#form-message').textContent = 'Claims cannot exceed 1,000 characters.';
    claimInput.focus();
    return;
  }
  await runClaimCheck(claim);
});
$('#loading-retry').addEventListener('click', () => {
  if (lastSubmittedClaim) {
    runClaimCheck(lastSubmittedClaim);
  }
});
$('#loading-cancel').addEventListener('click', () => {
  closeLoadingOverlay({ focusInput: true });
});
async function copyTextWithFallback(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    await navigator.clipboard.writeText(text);
    return;
  }
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  document.body.append(textarea);
  textarea.select();
  const ok = document.execCommand('copy');
  textarea.remove();
  if (!ok) {
    throw new Error('Clipboard copy failed');
  }
}

function setShareFeedback(button, tempLabel, defaultLabel, statusMessage) {
  const statusEl = $('#share-status');
  if (statusEl) {
    statusEl.textContent = statusMessage;
  }
  if (button && tempLabel) {
    button.textContent = tempLabel;
    setTimeout(() => {
      if (button.textContent === tempLabel) {
        button.textContent = defaultLabel;
      }
    }, 2400);
  }
}

$('#copy-verdict').addEventListener('click', async () => {
  if (!currentShareRecord) {
    return;
  }
  const button = $('#copy-verdict');
  const canonicalUrl = buildCanonicalCheckUrl(currentShareRecord.public_id);
  const formatted = formatClipboardSummary(currentShareRecord, canonicalUrl);
  try {
    await copyTextWithFallback(formatted);
    setShareFeedback(
      button,
      'Copied!',
      'Copy verdict summary',
      'Verdict summary copied to clipboard.',
    );
  } catch {
    setShareFeedback(
      button,
      null,
      'Copy verdict summary',
      'Unable to access clipboard. Please copy the summary text manually.',
    );
  }
});

$('#share-result').addEventListener('click', async () => {
  if (!currentShareRecord || !currentShareRecord.public_id) {
    return;
  }
  const button = $('#share-result');
  const canonicalUrl = buildCanonicalCheckUrl(currentShareRecord.public_id);
  if (typeof navigator.share === 'function') {
    try {
      await navigator.share({
        title: 'TAMA RAW? Claim Verification',
        text: currentShareRecord.claim,
        url: canonicalUrl,
      });
      setShareFeedback(
        button,
        'Shared!',
        'Share result link',
        'Result link shared.',
      );
      return;
    } catch (error) {
      if (error && error.name === 'AbortError') {
        return;
      }
    }
  }

  try {
    await copyTextWithFallback(canonicalUrl);
    setShareFeedback(
      button,
      'Link copied!',
      'Share result link',
      'Shareable result link copied to clipboard.',
    );
  } catch {
    setShareFeedback(
      button,
      null,
      'Share result link',
      `Share link: ${canonicalUrl}`,
    );
  }
});

$('#save-result').addEventListener('click', async () => {
  if (!currentShareRecord) {
    return;
  }
  const button = $('#save-result');
  const statusEl = $('#share-status');
  button.disabled = true;
  button.textContent = 'Saving image...';
  if (statusEl) {
    statusEl.textContent = 'Preparing PNG share card...';
  }
  try {
    const canonicalUrl = buildCanonicalCheckUrl(currentShareRecord.public_id);
    await exportShareCardPng(currentShareRecord, canonicalUrl);
    setShareFeedback(
      button,
      'Image saved!',
      'Save as image',
      'PNG share card downloaded.',
    );
  } catch {
    button.textContent = 'Save as image';
    if (statusEl) {
      statusEl.textContent = 'Could not generate PNG image. Please try again.';
    }
  } finally {
    button.disabled = false;
  }
});

function parseCheckPublicId(pathname) {
  const match = pathname.match(/^\/checks\/([^/]+)\/?$/);
  if (!match) {
    return null;
  }
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return match[1];
  }
}

async function openCheckRoute(publicId, { pushState = true, preloadedRecord = null } = {}) {
  if (routeAbortController) {
    routeAbortController.abort();
  }
  const controller = new AbortController();
  routeAbortController = controller;

  const targetPath = `/checks/${encodeURIComponent(publicId)}`;
  if (pushState && window.location.pathname !== targetPath) {
    window.history.pushState({ checkId: publicId }, '', targetPath);
  }

  document.body.classList.add('is-shared-result-page');
  window.scrollTo({ top: 0, behavior: 'smooth' });

  if (preloadedRecord) {
    currentShareRecord = preloadedRecord;
    renderPublicCheck(preloadedRecord);
    $('#result-title').focus();
    return;
  }

  try {
    const record = await fetchPublicCheck(publicId, { signal: controller.signal });
    if (controller.signal.aborted) {
      return;
    }
    if (!record) {
      currentShareRecord = null;
      renderUnavailableCheck();
      $('#unavailable-title').focus();
      return;
    }
    currentShareRecord = record;
    renderPublicCheck(record);
    $('#result-title').focus();
  } catch (error) {
    if (error && error.name === 'AbortError') {
      return;
    }
    currentShareRecord = null;
    renderUnavailableCheck({
      title: 'Unable to load verification result',
      message: error?.message || 'This verification result could not be loaded right now.',
    });
  } finally {
    if (routeAbortController === controller) {
      routeAbortController = null;
    }
  }
}

function exitCheckRoute({ targetHash = '#check', pushState = true } = {}) {
  if (routeAbortController) {
    routeAbortController.abort();
    routeAbortController = null;
  }
  document.body.classList.remove('is-shared-result-page');
  $('#result-view').hidden = true;
  currentShareRecord = null;

  if (pushState) {
    const nextUrl = targetHash && targetHash !== '#check' ? `/${targetHash}` : '/';
    window.history.pushState({}, '', nextUrl);
  }

  const targetEl = targetHash ? document.querySelector(targetHash) : null;
  if (targetEl) {
    targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } else {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
}

latestChecksController = initLatestChecks({
  onNavigateToCheck: (publicId, record) => {
    openCheckRoute(publicId, { pushState: true, preloadedRecord: record });
  },
});

$('#result-back').addEventListener('click', event => {
  if (
    document.body.classList.contains('is-shared-result-page')
    || parseCheckPublicId(window.location.pathname)
  ) {
    event.preventDefault();
    exitCheckRoute({ targetHash: '#check', pushState: true });
    claimInput.focus();
  }
});

['#unavailable-check-link', '#unavailable-latest-link', '#sidebar-view-all'].forEach(selector => {
  const link = $(selector);
  if (!link) {
    return;
  }
  link.addEventListener('click', event => {
    event.preventDefault();
    const hash = link.getAttribute('href')?.replace(/^\/+/, '') || '#check';
    exitCheckRoute({ targetHash: hash, pushState: true });
  });
});

window.addEventListener('popstate', () => {
  const publicId = parseCheckPublicId(window.location.pathname);
  if (publicId) {
    openCheckRoute(publicId, { pushState: false });
  } else {
    exitCheckRoute({
      targetHash: window.location.hash || '#check',
      pushState: false,
    });
  }
});

const initialPublicId = parseCheckPublicId(window.location.pathname);
if (initialPublicId) {
  openCheckRoute(initialPublicId, { pushState: false });
}

function loadChecklistState() {
  try {
    const raw = window.localStorage.getItem(CHECKLIST_STORAGE_KEY);
    if (!raw) {
      return {};
    }
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return {};
    }
    const sanitized = {};
    for (const [key, value] of Object.entries(parsed)) {
      if (VALID_CHECKLIST_ITEM_IDS.has(key) && value === true) {
        sanitized[key] = true;
      }
    }
    return sanitized;
  } catch {
    return {};
  }
}

function saveChecklistState(state) {
  try {
    const nextState = {};
    for (const [key, value] of Object.entries(state)) {
      if (VALID_CHECKLIST_ITEM_IDS.has(key) && value === true) {
        nextState[key] = true;
      }
    }
    if (!Object.keys(nextState).length) {
      window.localStorage.removeItem(CHECKLIST_STORAGE_KEY);
      return;
    }
    window.localStorage.setItem(CHECKLIST_STORAGE_KEY, JSON.stringify(nextState));
  } catch {
    // Ignore storage access errors (e.g. private browsing or quota limits).
  }
}

function clearChecklistState() {
  try {
    window.localStorage.removeItem(CHECKLIST_STORAGE_KEY);
  } catch {
    // Ignore storage access errors.
  }
}

function updateChecklistProgress() {
  const inputs = $$('#checklist-items input[type="checkbox"]');
  const total = inputs.length;
  const checked = inputs.filter(input => input.checked).length;
  const progressEl = $('#checklist-progress');
  if (progressEl) {
    progressEl.textContent = `${checked}/${total} packed`;
    progressEl.classList.toggle('is-complete', total > 0 && checked === total);
  }
}

function syncChecklistFromStorage() {
  const savedState = loadChecklistState();
  $$('#checklist-items input[type="checkbox"]').forEach(input => {
    const isChecked = Boolean(savedState[input.dataset.itemId]);
    input.checked = isChecked;
    const label = input.closest('.checklist-item');
    if (label) {
      label.classList.toggle('is-checked', isChecked);
    }
  });
  updateChecklistProgress();
}

function renderChecklistItems(itemIds) {
  const container = $('#checklist-items');
  if (!container) {
    return;
  }
  const savedState = loadChecklistState();
  const fragment = document.createDocumentFragment();

  itemIds.forEach(itemId => {
    const item = CHECKLIST_ITEMS[itemId];
    if (!item) {
      return;
    }
    const isChecked = Boolean(savedState[item.id]);
    const label = document.createElement('label');
    label.className = 'checklist-item';
    label.htmlFor = `checklist-item-${item.id}`;
    label.classList.toggle('is-checked', isChecked);

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.id = `checklist-item-${item.id}`;
    checkbox.dataset.itemId = item.id;
    checkbox.checked = isChecked;

    const text = document.createElement('span');
    text.textContent = item.label;

    label.append(checkbox, text);
    fragment.append(label);
  });

  container.replaceChildren(fragment);
  updateChecklistProgress();
}

function renderHazard(key) {
  const data = hazardData[key];
  if (!data) {
    return;
  }
  $('#hazard-badge').textContent = key.toUpperCase(); $('#hazard-heading').textContent = data.title; $('#hazard-description').textContent = data.desc; $('#scale-heading').textContent = data.scale;
  const mapLabel = $('#map-label');
  if (mapLabel) {
    mapLabel.textContent = data.image;
  }
  const hazardImage = $('#hazard-image');
  if (hazardImage) {
    hazardImage.src = data.imageSrc;
    hazardImage.alt = data.imageAlt;
  }
  const hazardCredit = $('#hazard-credit');
  if (hazardCredit) {
    if (data.creditUrl) {
      const link = document.createElement('a');
      link.href = data.creditUrl;
      link.target = '_blank';
      link.rel = 'noreferrer';
      link.textContent = data.creditText;
      hazardCredit.replaceChildren(link);
    } else {
      hazardCredit.textContent = data.creditText;
    }
  }
  const tipPanel = $('#tip-panel'); tipPanel.hidden = !data.tips; $('#tip-heading').textContent = ({ flood: 'Before you trust a flood photo', earthquake: 'Magnitude, intensity and predictions', volcano: 'Know the volcano hazards', landslide: 'Where the risk is higher' })[key] || ''; $('#agency-reference-label').textContent = data.ref; $('#agency-reference').href = data.url; $('#checklist-heading').textContent = key === 'earthquake' || key === 'volcano' ? `${key[0].toUpperCase() + key.slice(1)}-ready checklist` : 'Go-bag checklist'; $('#myth-heading').textContent = data.myth;
  $('#scale-list').innerHTML = data.rows.map(row => `<div class="scale-row scale-${row[2]}"><b>${row[0]}</b><span>${row[1]}</span></div>`).join('');
  $('#tip-grid').innerHTML = (data.tips || []).map(tip => `<article><h4>${tip[0]}</h4><p>${tip[1]}</p></article>`).join('');
  $('#phase-grid').innerHTML = data.phases.map((phase, index) => `<article class="phase-card"><div class="phase-title"><b>${index + 1}</b><h4>${phase[0]}</h4></div><ul>${phase.slice(1).map(line => `<li>${line}</li>`).join('')}</ul></article>`).join('');
  renderChecklistItems(data.checklist);
  $('#myth-list').innerHTML = data.myths.map(myth => `<li>${myth}</li>`).join('');
}
$$('.hazard-tab').forEach(button => button.addEventListener('click', () => { $$('.hazard-tab').forEach(tab => { const selected = tab === button; tab.classList.toggle('selected', selected); tab.setAttribute('aria-selected', selected); }); renderHazard(button.dataset.hazard); }));
renderHazard('typhoon');
$('#checklist-items').addEventListener('change', event => {
  const input = event.target.closest('input[type="checkbox"]');
  if (!input) {
    return;
  }
  const itemId = input.dataset.itemId;
  if (!itemId || !VALID_CHECKLIST_ITEM_IDS.has(itemId)) {
    return;
  }
  const label = input.closest('.checklist-item');
  if (label) {
    label.classList.toggle('is-checked', input.checked);
  }
  const nextState = loadChecklistState();
  if (input.checked) {
    nextState[itemId] = true;
  } else {
    delete nextState[itemId];
  }
  saveChecklistState(nextState);
  updateChecklistProgress();
});
$('#reset-checklist').addEventListener('click', () => {
  clearChecklistState();
  $$('#checklist-items input[type="checkbox"]').forEach(input => {
    input.checked = false;
    const label = input.closest('.checklist-item');
    if (label) {
      label.classList.remove('is-checked');
    }
  });
  updateChecklistProgress();
});
function getStoredTheme() {
  try {
    const value = window.localStorage.getItem(THEME_STORAGE_KEY);
    return value === 'light' || value === 'dark' ? value : null;
  } catch {
    return null;
  }
}

function saveTheme(theme) {
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Ignore storage access errors (e.g. private browsing or quota limits).
  }
}

function getPreferredTheme() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light';
}

function resolveTheme() {
  return getStoredTheme() || getPreferredTheme();
}

function applyTheme(theme) {
  const normalized = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = normalized;
  const themeMeta = document.querySelector('meta[name="theme-color"]');
  if (themeMeta) {
    themeMeta.setAttribute('content', THEME_COLORS[normalized]);
  }
  const toggleButton = $('#theme-toggle');
  if (toggleButton) {
    const isDark = normalized === 'dark';
    const nextLabel = isDark ? 'Switch to light mode' : 'Switch to dark mode';
    toggleButton.setAttribute('aria-pressed', String(isDark));
    toggleButton.setAttribute('aria-label', nextLabel);
    toggleButton.setAttribute('title', nextLabel);
  }
}

applyTheme(resolveTheme());

const themeToggleButton = $('#theme-toggle');
if (themeToggleButton) {
  themeToggleButton.addEventListener('click', () => {
    const nextTheme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    saveTheme(nextTheme);
    applyTheme(nextTheme);
  });
}

const colorSchemeQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
if (colorSchemeQuery && typeof colorSchemeQuery.addEventListener === 'function') {
  colorSchemeQuery.addEventListener('change', () => {
    if (!getStoredTheme()) {
      applyTheme(resolveTheme());
    }
  });
}

window.addEventListener('storage', event => {
  if (event.key === CHECKLIST_STORAGE_KEY || event.key === null) {
    syncChecklistFromStorage();
  }
  if (event.key === THEME_STORAGE_KEY || event.key === null) {
    applyTheme(resolveTheme());
  }
});
$('#print-checklist').addEventListener('click', () => window.print());

const menuButton = $('.menu-toggle');
const primaryNav = $('#primary-nav');
const navLinks = $$('.primary-nav .nav-link');
const moveNavLine = link => { if (!link) return; const linkRect = link.getBoundingClientRect(); const navRect = primaryNav.getBoundingClientRect(); primaryNav.style.setProperty('--nav-line-left', `${linkRect.left - navRect.left}px`); primaryNav.style.setProperty('--nav-line-width', `${linkRect.width}px`); };
const activeNavLink = () => $('.primary-nav .nav-link.active');
moveNavLine(activeNavLink());
const updateNavForScroll = () => {
  const scrollPosition = window.scrollY + $('.site-header').offsetHeight + 40;
  let currentLink = navLinks[0];
  navLinks.forEach(link => { const section = document.querySelector(link.getAttribute('href')); if (section && section.offsetTop <= scrollPosition) currentLink = link; });
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) currentLink = navLinks[navLinks.length - 1];
  navLinks.forEach(link => link.classList.toggle('active', link === currentLink));
  moveNavLine(currentLink);
};
window.addEventListener('scroll', updateNavForScroll, { passive: true });
updateNavForScroll();
primaryNav.addEventListener('mouseover', event => { const link = event.target.closest('.nav-link'); if (link && primaryNav.contains(link)) moveNavLine(link); });
primaryNav.addEventListener('mouseleave', () => moveNavLine(activeNavLink()));
window.addEventListener('resize', () => moveNavLine(activeNavLink()));
menuButton.addEventListener('click', () => { const open = menuButton.getAttribute('aria-expanded') !== 'true'; menuButton.setAttribute('aria-expanded', open); primaryNav.classList.toggle('nav-open', open); if (open) moveNavLine(activeNavLink()); });
navLinks.forEach(link => link.addEventListener('click', event => {
  navLinks.forEach(item => item.classList.toggle('active', item === link));
  moveNavLine(link);
  menuButton.setAttribute('aria-expanded', 'false');
  primaryNav.classList.remove('nav-open');
  if (document.body.classList.contains('is-shared-result-page')) {
    event.preventDefault();
    exitCheckRoute({ targetHash: link.getAttribute('href') || '#check', pushState: true });
  }
}));

$$('.brand, .button-emergency, .verdict-guide > a, .footer-inner a').forEach(link => {
  link.addEventListener('click', event => {
    if (!document.body.classList.contains('is-shared-result-page')) {
      return;
    }
    const href = link.getAttribute('href') || '#check';
    if (!href.includes('#')) {
      return;
    }
    event.preventDefault();
    const hash = `#${href.split('#')[1]}`;
    exitCheckRoute({ targetHash: hash, pushState: true });
  });
});