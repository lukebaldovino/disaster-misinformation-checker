const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';

export const API_BASE_URL = (
  window.TAMARAW_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function getErrorMessage(payload, status) {
  if (payload && typeof payload.detail === 'string') {
    return payload.detail;
  }
  if (status === 422) {
    return 'Please enter a valid disaster-related claim.';
  }
  return 'The claim could not be checked right now. Please try again.';
}

function validateAssessment(payload) {
  const validVerdicts = ['SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE'];
  const validEvidence = payload && Array.isArray(payload.evidence)
    && payload.evidence.every(item => item
      && typeof item === 'object'
      && typeof item.text === 'string'
      && item.text.trim().length > 0);

  if (!payload || typeof payload !== 'object'
      || typeof payload.claim !== 'string'
      || !validVerdicts.includes(payload.verdict)
      || typeof payload.explanation !== 'string'
      || !validEvidence) {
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
  return validateAssessment(payload);
}
