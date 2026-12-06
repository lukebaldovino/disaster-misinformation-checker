const DEFAULT_API_BASE_URL =
  window.location.port === '5500'
    ? 'http://127.0.0.1:8000'
    : window.location.origin;

export const API_BASE_URL = (
  window.TAMARAW_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, '');

const VALID_VERDICTS = ['SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE'];
const VALID_CLASSIFICATIONS = [
  'RELEVANT',
  'SCIENTIFIC_CONTEXT',
  'CONTEXTUAL',
  'UNRELATED',
  'OUTDATED',
];
const VALID_THUMBNAIL_CATEGORIES = [
  'Earthquake',
  'Typhoon / Tropical Cyclone',
  'Flood / Heavy Rainfall',
  'Volcano',
  'Tsunami',
  'Landslide',
  'Other / General Disaster',
];

export class ApiError extends Error {
  constructor(message, status = 0, stage = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.stage = stage;
  }
}

function getErrorMessage(payload, status) {
  if (payload && typeof payload.detail === 'string') {
    return payload.detail;
  }
  if (status === 413) {
    return 'Your submission is too large. Please keep claims within 1,000 characters.';
  }
  if (status === 429) {
    return 'Too many verification requests. Please wait a moment and try again.';
  }
  if (status === 422) {
    return 'Please enter a valid disaster-related claim (5 to 1,000 characters).';
  }
  if (status === 503) {
    return 'The AI verification service is temporarily busy. Please try again in a moment.';
  }
  return 'The claim could not be checked right now. Please try again.';
}

function isStringArray(value) {
  return Array.isArray(value) && value.every(item => typeof item === 'string');
}

function validateRejection(payload) {
  const validReasons = ['UNRELATED', 'UNSAFE_INPUT'];
  if (!payload || typeof payload !== 'object'
      || payload.status !== 'REJECTED'
      || !validReasons.includes(payload.reason_code)
      || typeof payload.claim !== 'string'
      || typeof payload.title !== 'string'
      || typeof payload.explanation !== 'string') {
    throw new ApiError('The backend returned an unexpected rejection response.');
  }
  return payload;
}

function validateAssessment(payload) {
  const validSources = payload && Array.isArray(payload.sources)
    && payload.sources.every(item => item
      && typeof item === 'object'
      && typeof item.title === 'string'
      && typeof item.subtitle === 'string'
      && typeof item.source_type_label === 'string'
      && (item.classification === undefined || VALID_CLASSIFICATIONS.includes(item.classification))
      && (item.classification_label === undefined || typeof item.classification_label === 'string'));

  const validExplanation = payload
    && payload.explanation
    && typeof payload.explanation === 'object'
    && typeof payload.explanation.summary === 'string'
    && typeof payload.explanation.evidence_assessment === 'string'
    && typeof payload.explanation.limitation === 'string';

  const validComparison = payload
    && payload.comparison
    && typeof payload.comparison === 'object'
    && isStringArray(payload.comparison.claim_points)
    && isStringArray(payload.comparison.source_points);

  const validStrength = payload
    && payload.evidence_strength
    && typeof payload.evidence_strength === 'object'
    && typeof payload.evidence_strength.bars === 'number'
    && typeof payload.evidence_strength.summary === 'string';

  const validCounts = typeof payload?.sources_retrieved === 'number'
    && typeof payload?.relevant_sources === 'number'
    && (payload?.scientific_context_sources === undefined
      || typeof payload?.scientific_context_sources === 'number');
  const validTimestamp = typeof payload?.verification_timestamp === 'string';

  const validPublicId = payload?.public_id === undefined
    || payload?.public_id === null
    || typeof payload?.public_id === 'string';
  const validCreatedAt = payload?.created_at === undefined
    || payload?.created_at === null
    || typeof payload?.created_at === 'string';

  if (!payload || typeof payload !== 'object'
      || typeof payload.claim !== 'string'
      || !VALID_VERDICTS.includes(payload.verdict)
      || typeof payload.verdict_summary !== 'string'
      || !validExplanation
      || !validComparison
      || !validStrength
      || !validCounts
      || !validTimestamp
      || !validSources
      || !validPublicId
      || !validCreatedAt) {
    throw new ApiError('The backend returned an unexpected response.');
  }
  return payload;
}

function validatePublicCheckItem(payload) {
  if (!payload || typeof payload !== 'object'
      || typeof payload.public_id !== 'string'
      || typeof payload.claim !== 'string'
      || !VALID_VERDICTS.includes(payload.verdict)
      || typeof payload.summary !== 'string'
      || !VALID_THUMBNAIL_CATEGORIES.includes(payload.thumbnail_category)
      || typeof payload.created_at !== 'string') {
    throw new ApiError('The backend returned an unexpected public check item.');
  }
  return payload;
}

export async function checkClaim(claim) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ claim }),
    });
  } catch {
    throw new ApiError(
      'Unable to reach the verification service. Please try again in a moment.',
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    if (response.ok) {
      throw new ApiError('The backend returned an unexpected response.', response.status);
    }
  }

  if (!response.ok) {
    throw new ApiError(getErrorMessage(payload, response.status), response.status);
  }
  if (payload && payload.status === 'REJECTED') {
    return validateRejection(payload);
  }
  return validateAssessment(payload);
}

function parseSseBlock(block) {
  const lines = block.replace(/\r\n/g, '\n').split('\n');
  let eventName = 'message';
  const dataLines = [];

  for (const line of lines) {
    if (!line || line.startsWith(':')) {
      continue;
    }
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (!dataLines.length) {
    return null;
  }

  try {
    return {
      event: eventName,
      data: JSON.parse(dataLines.join('\n')),
    };
  } catch {
    return null;
  }
}

export async function checkClaimStream(claim, { onStage, signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/check/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify({ claim }),
      signal,
    });
  } catch (error) {
    if (error && error.name === 'AbortError') {
      throw error;
    }
    throw new ApiError(
      'Unable to reach the verification service. Please try again in a moment.',
    );
  }

  if (!response.ok) {
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new ApiError(getErrorMessage(payload, response.status), response.status);
  }

  if (!response.body) {
    throw new ApiError('The server did not return a readable verification stream.', response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finalAssessment = null;
  let finalRejection = null;

  const handleParsed = parsed => {
    if (!parsed) {
      return;
    }
    if (parsed.event === 'stage') {
      if (typeof onStage === 'function') {
        onStage(parsed.data);
      }
      return;
    }
    if (parsed.event === 'result') {
      finalAssessment = validateAssessment(parsed.data);
      return;
    }
    if (parsed.event === 'rejected') {
      finalRejection = validateRejection(parsed.data);
      return;
    }
    if (parsed.event === 'error') {
      const status = typeof parsed.data?.status_code === 'number' ? parsed.data.status_code : 502;
      const stage = typeof parsed.data?.stage === 'string' ? parsed.data.stage : null;
      throw new ApiError(getErrorMessage(parsed.data, status), status, stage);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
    let separatorIndex = buffer.indexOf('\n\n');
    while (separatorIndex !== -1) {
      const block = buffer.slice(0, separatorIndex);
      buffer = buffer.slice(separatorIndex + 2);
      handleParsed(parseSseBlock(block));
      separatorIndex = buffer.indexOf('\n\n');
    }
  }

  buffer += decoder.decode().replace(/\r\n/g, '\n');
  if (buffer.trim()) {
    handleParsed(parseSseBlock(buffer));
  }

  if (finalRejection) {
    return finalRejection;
  }
  if (!finalAssessment) {
    throw new ApiError('Verification ended before a verdict was received.');
  }
  return finalAssessment;
}

export async function fetchRecentChecks({
  search = '',
  verdict = '',
  limit = 10,
  offset = 0,
  signal,
} = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const trimmedSearch = typeof search === 'string' ? search.trim() : '';
  if (trimmedSearch) {
    params.set('search', trimmedSearch);
  }
  if (VALID_VERDICTS.includes(verdict)) {
    params.set('verdict', verdict);
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/checks/recent?${params.toString()}`, {
      signal,
    });
  } catch (error) {
    if (error && error.name === 'AbortError') {
      throw error;
    }
    throw new ApiError(
      'Unable to load recent checks right now. Please try again in a moment.',
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new ApiError(
      getErrorMessage(payload, response.status),
      response.status,
    );
  }

  if (!payload || typeof payload !== 'object'
      || !Array.isArray(payload.items)
      || typeof payload.total !== 'number'
      || typeof payload.limit !== 'number'
      || typeof payload.offset !== 'number'
      || typeof payload.has_more !== 'boolean') {
    throw new ApiError('The backend returned an unexpected recent checks response.');
  }

  return {
    items: payload.items.map(validatePublicCheckItem),
    total: payload.total,
    limit: payload.limit,
    offset: payload.offset,
    has_more: payload.has_more,
  };
}

export async function fetchPublicCheck(publicId, { signal } = {}) {
  let response;
  try {
    response = await fetch(
      `${API_BASE_URL}/api/checks/${encodeURIComponent(publicId)}`,
      { signal },
    );
  } catch (error) {
    if (error && error.name === 'AbortError') {
      throw error;
    }
    throw new ApiError(
      'Unable to load this verification result right now. Please try again in a moment.',
    );
  }

  if (response.status === 404) {
    return null;
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    throw new ApiError(
      getErrorMessage(payload, response.status),
      response.status,
    );
  }

  return validatePublicCheckItem(payload);
}
