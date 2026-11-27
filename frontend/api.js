const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';

export const API_BASE_URL = (
  window.TAMARAW_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, '');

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
  const validVerdicts = ['SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE'];
  const validSources = payload && Array.isArray(payload.sources)
    && payload.sources.every(item => item
      && typeof item === 'object'
      && typeof item.title === 'string'
      && typeof item.subtitle === 'string'
      && typeof item.source_type_label === 'string');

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

  if (!payload || typeof payload !== 'object'
      || typeof payload.claim !== 'string'
      || !validVerdicts.includes(payload.verdict)
      || typeof payload.verdict_summary !== 'string'
      || typeof payload.explanation !== 'string'
      || !validComparison
      || !validStrength
      || !validSources) {
    throw new ApiError('The backend returned an unexpected response.');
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
      'Unable to reach the checker. Make sure the FastAPI server is running.',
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
      'Unable to reach the checker. Make sure the FastAPI server is running.',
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
