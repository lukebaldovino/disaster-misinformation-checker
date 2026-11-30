import { fetchRecentChecks } from './api.js';
import { buildCanonicalCheckUrl } from './share-card.js';

export const THUMBNAIL_MAP = {
  Earthquake: {
    src: '/assets/latest-checks-thumbnails/quake-thumb.png',
    alt: 'Earthquake hazard thumbnail',
    shortLabel: 'EARTHQUAKE',
  },
  'Typhoon / Tropical Cyclone': {
    src: '/assets/latest-checks-thumbnails/typhoon-thumb.png',
    alt: 'Typhoon and tropical cyclone thumbnail',
    shortLabel: 'TYPHOON',
  },
  'Flood / Heavy Rainfall': {
    src: '/assets/latest-checks-thumbnails/flood-thumb.png',
    alt: 'Flood and heavy rainfall thumbnail',
    shortLabel: 'FLOOD',
  },
  Volcano: {
    src: '/assets/latest-checks-thumbnails/volcano-thumb.png',
    alt: 'Volcano hazard thumbnail',
    shortLabel: 'VOLCANO',
  },
  Tsunami: {
    src: '/assets/latest-checks-thumbnails/tsunami-thumb.png',
    alt: 'Tsunami hazard thumbnail',
    shortLabel: 'TSUNAMI',
  },
  Landslide: {
    src: '/assets/latest-checks-thumbnails/landslide-thumbnail.png',
    alt: 'Landslide hazard thumbnail',
    shortLabel: 'LANDSLIDE',
  },
  'Other / General Disaster': {
    src: '/assets/latest-checks-thumbnails/general-disaster-thumb.png',
    alt: 'General disaster preparedness thumbnail',
    shortLabel: 'DISASTER',
  },
};

const VERDICT_BADGES = {
  SUPPORTED: { label: '● Supported', className: 'status-supported' },
  CONTRADICTED: { label: '● Contradicted', className: 'status-contradicted' },
  INSUFFICIENT_EVIDENCE: { label: '● Insufficient', className: 'status-insufficient' },
};

const FILTER_TO_VERDICT = {
  all: '',
  supported: 'SUPPORTED',
  contradicted: 'CONTRADICTED',
  insufficient: 'INSUFFICIENT_EVIDENCE',
};

const DEFAULT_PAGE_SIZE = 10;

export function getThumbnailAsset(category) {
  return THUMBNAIL_MAP[category] || THUMBNAIL_MAP['Other / General Disaster'];
}

export function formatCheckDate(isoTimestamp) {
  const date = new Date(isoTimestamp);
  if (Number.isNaN(date.getTime())) {
    return 'Recent';
  }
  return date.toLocaleDateString('en-US', {
    timeZone: 'Asia/Manila',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
  });
}

function attachNavigationHandler(link, publicId, record, onNavigate) {
  link.addEventListener('click', event => {
    if (
      event.defaultPrevented
      || event.button !== 0
      || event.metaKey
      || event.ctrlKey
      || event.shiftKey
      || event.altKey
    ) {
      return;
    }
    event.preventDefault();
    if (typeof onNavigate === 'function') {
      onNavigate(publicId, record);
    }
  });
}

function buildCheckCard(item, onNavigate) {
  const card = document.createElement('a');
  card.className = 'check-item';
  card.href = buildCanonicalCheckUrl(item.public_id);
  card.dataset.verdict = item.verdict;
  attachNavigationHandler(card, item.public_id, item, onNavigate);

  const thumbInfo = getThumbnailAsset(item.thumbnail_category);
  const img = document.createElement('img');
  img.src = thumbInfo.src;
  img.alt = thumbInfo.alt;
  img.loading = 'lazy';

  const body = document.createElement('div');
  body.className = 'check-item-body';

  const badgeInfo = VERDICT_BADGES[item.verdict] || VERDICT_BADGES.INSUFFICIENT_EVIDENCE;
  const badge = document.createElement('span');
  badge.className = `status ${badgeInfo.className}`;
  badge.textContent = badgeInfo.label;

  const title = document.createElement('h3');
  title.textContent = item.claim;

  const summary = document.createElement('p');
  summary.textContent = item.summary;

  const time = document.createElement('time');
  time.dateTime = item.created_at;
  time.textContent = formatCheckDate(item.created_at);

  body.append(badge, title, summary, time);

  const arrow = document.createElement('span');
  arrow.className = 'item-arrow';
  arrow.setAttribute('aria-hidden', 'true');
  arrow.textContent = '›';

  card.append(img, body, arrow);
  return card;
}

function buildSidebarCheckCard(item, onNavigate) {
  const link = document.createElement('a');
  link.className = 'sidebar-check';
  link.href = buildCanonicalCheckUrl(item.public_id);
  attachNavigationHandler(link, item.public_id, item, onNavigate);

  const thumbInfo = getThumbnailAsset(item.thumbnail_category);
  const img = document.createElement('img');
  img.src = thumbInfo.src;
  img.alt = '';
  img.loading = 'lazy';

  const span = document.createElement('span');
  const tag = document.createElement('b');
  tag.textContent = thumbInfo.shortLabel;

  const title = document.createElement('strong');
  title.textContent = item.claim;

  span.append(tag, title);

  const arrow = document.createElement('i');
  arrow.setAttribute('aria-hidden', 'true');
  arrow.textContent = '›';

  link.append(img, span, arrow);
  return link;
}

export function initLatestChecks({ onNavigateToCheck } = {}) {
  const listEl = document.querySelector('#checks-list');
  const emptyEl = document.querySelector('#empty-checks');
  const searchInput = document.querySelector('#check-search');
  const filterButtons = [...document.querySelectorAll('.filter-chip')];
  const paginationEl = document.querySelector('#checks-pagination');
  const prevBtn = document.querySelector('#checks-prev');
  const nextBtn = document.querySelector('#checks-next');
  const pageInfoEl = document.querySelector('#checks-page-info');
  const countInfoEl = document.querySelector('#checks-count-info');
  const sidebarListEl = document.querySelector('#sidebar-latest-list');

  let activeFilter = 'all';
  let searchTerm = '';
  let currentOffset = 0;
  let totalItems = 0;
  let debounceTimer = null;
  let listController = null;
  let sidebarController = null;

  function setEmptyMessage(message) {
    emptyEl.textContent = message;
    emptyEl.hidden = false;
  }

  function updatePagination(itemsCount, total, limit, offset) {
    totalItems = total;
    if (total === 0 || itemsCount === 0) {
      paginationEl.hidden = true;
      return;
    }

    const totalPages = Math.max(1, Math.ceil(total / limit));
    const currentPage = Math.floor(offset / limit) + 1;
    const startNum = offset + 1;
    const endNum = offset + itemsCount;

    countInfoEl.textContent = `Showing ${startNum}–${endNum} of ${total}`;
    pageInfoEl.textContent = `Page ${currentPage} of ${totalPages}`;
    prevBtn.disabled = offset <= 0;
    nextBtn.disabled = offset + itemsCount >= total;
    paginationEl.hidden = false;
  }

  async function loadChecks({ resetOffset = false } = {}) {
    if (resetOffset) {
      currentOffset = 0;
    }
    if (listController) {
      listController.abort();
    }
    const controller = new AbortController();
    listController = controller;

    listEl.setAttribute('aria-busy', 'true');
    if (!listEl.children.length) {
      setEmptyMessage('Loading recent checks...');
    }

    try {
      const verdict = FILTER_TO_VERDICT[activeFilter] || '';
      const data = await fetchRecentChecks({
        search: searchTerm,
        verdict,
        limit: DEFAULT_PAGE_SIZE,
        offset: currentOffset,
        signal: controller.signal,
      });

      if (controller.signal.aborted) {
        return;
      }

      listEl.replaceChildren();
      if (!data.items.length) {
        if (currentOffset > 0 && data.total > 0) {
          currentOffset = 0;
          await loadChecks({ resetOffset: false });
          return;
        }
        const hasQuery = Boolean(searchTerm.trim()) || activeFilter !== 'all';
        setEmptyMessage(
          hasQuery
            ? 'No verified checks match your search or filter.'
            : 'No verified disaster checks yet. Submit a claim above to run the first check.',
        );
        updatePagination(0, 0, DEFAULT_PAGE_SIZE, 0);
        return;
      }

      emptyEl.hidden = true;
      const fragment = document.createDocumentFragment();
      data.items.forEach(item => {
        fragment.append(buildCheckCard(item, onNavigateToCheck));
      });
      listEl.append(fragment);
      updatePagination(data.items.length, data.total, data.limit, data.offset);
    } catch (error) {
      if (error && error.name === 'AbortError') {
        return;
      }
      listEl.replaceChildren();
      paginationEl.hidden = true;
      setEmptyMessage(
        error?.message || 'Unable to load latest checks right now.',
      );
    } finally {
      if (listController === controller) {
        listController = null;
      }
      listEl.removeAttribute('aria-busy');
    }
  }

  async function loadSidebarChecks() {
    if (!sidebarListEl) {
      return;
    }
    if (sidebarController) {
      sidebarController.abort();
    }
    const controller = new AbortController();
    sidebarController = controller;

    try {
      const data = await fetchRecentChecks({
        limit: 3,
        offset: 0,
        signal: controller.signal,
      });
      if (controller.signal.aborted) {
        return;
      }
      sidebarListEl.replaceChildren();
      if (!data.items.length) {
        const empty = document.createElement('p');
        empty.className = 'sidebar-empty';
        empty.textContent = 'No recent checks available yet.';
        sidebarListEl.append(empty);
        return;
      }
      const fragment = document.createDocumentFragment();
      data.items.forEach(item => {
        fragment.append(buildSidebarCheckCard(item, onNavigateToCheck));
      });
      sidebarListEl.append(fragment);
    } catch (error) {
      if (error && error.name === 'AbortError') {
        return;
      }
      sidebarListEl.replaceChildren();
      const fallback = document.createElement('p');
      fallback.className = 'sidebar-empty';
      fallback.textContent = 'Recent checks unavailable right now.';
      sidebarListEl.append(fallback);
    } finally {
      if (sidebarController === controller) {
        sidebarController = null;
      }
    }
  }

  filterButtons.forEach(button => {
    button.addEventListener('click', () => {
      const nextFilter = button.dataset.filter || 'all';
      if (nextFilter === activeFilter) {
        return;
      }
      activeFilter = nextFilter;
      filterButtons.forEach(chip => {
        chip.classList.toggle('active', chip === button);
      });
      loadChecks({ resetOffset: true });
    });
  });

  if (searchInput) {
    searchInput.addEventListener('input', () => {
      searchTerm = searchInput.value;
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        loadChecks({ resetOffset: true });
      }, 250);
    });
  }

  if (prevBtn) {
    prevBtn.addEventListener('click', () => {
      if (currentOffset <= 0) {
        return;
      }
      currentOffset = Math.max(0, currentOffset - DEFAULT_PAGE_SIZE);
      loadChecks({ resetOffset: false });
    });
  }

  if (nextBtn) {
    nextBtn.addEventListener('click', () => {
      if (currentOffset + DEFAULT_PAGE_SIZE >= totalItems) {
        return;
      }
      currentOffset += DEFAULT_PAGE_SIZE;
      loadChecks({ resetOffset: false });
    });
  }

  loadChecks({ resetOffset: true });
  loadSidebarChecks();

  return {
    reload({ resetOffset = false } = {}) {
      return Promise.all([
        loadChecks({ resetOffset }),
        loadSidebarChecks(),
      ]);
    },
  };
}
