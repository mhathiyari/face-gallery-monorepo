/* ===================================================
   Face Gallery - Production Sidebar App
   All API endpoints, state management, and data flow
   preserved. UX polish layer added.
   =================================================== */

// ---------------------------------------------------
//  State
// ---------------------------------------------------

const state = {
  collections: [],
  activeCollection: null,
  people: [],
  activePerson: null,
  ownerMode: false,
  currentJobId: null,
  cropMode: true,
  shares: { collection_link: null, people: {} },
  currentPage: 'people',
  sidebarCollectionsOpen: true,
};

// ---------------------------------------------------
//  DOM Helpers
// ---------------------------------------------------

const el = (id) => document.getElementById(id);

function qs(selector, parent) {
  return (parent || document).querySelector(selector);
}

function qsa(selector, parent) {
  return (parent || document).querySelectorAll(selector);
}

// ---------------------------------------------------
//  API Helper
// ---------------------------------------------------

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return response.json();
}

// ---------------------------------------------------
//  Toast Notifications (stackable)
// ---------------------------------------------------

/**
 * Show a toast notification. Toasts stack in the container.
 * @param {string} message
 * @param {object} opts - { duration, type } where type is 'default'|'error'|'success'
 */
function showToast(message, opts = {}) {
  const { duration = 3000, type = 'default' } = typeof opts === 'number'
    ? { duration: opts }
    : opts;

  const container = el('toastContainer');
  const toast = document.createElement('div');
  toast.className = 'toast';
  if (type === 'error') toast.classList.add('toast-error');
  if (type === 'success') toast.classList.add('toast-success');
  toast.textContent = message;
  container.appendChild(toast);

  // Trigger reflow then show
  requestAnimationFrame(() => {
    toast.classList.add('show');
  });

  const dismiss = () => {
    toast.classList.remove('show');
    toast.addEventListener('transitionend', () => toast.remove(), { once: true });
    // Fallback removal if transitionend doesn't fire
    setTimeout(() => { if (toast.parentNode) toast.remove(); }, 400);
  };

  setTimeout(dismiss, duration);
}

function showError(error) {
  showToast(error.message || String(error), { duration: 5000, type: 'error' });
}

// ---------------------------------------------------
//  Navigation
// ---------------------------------------------------

function navigateTo(page) {
  state.currentPage = page;

  // Update nav items
  qsa('.nav-item').forEach((item) => {
    const isActive = item.dataset.nav === page;
    item.classList.toggle('active', isActive);
    if (isActive) {
      item.setAttribute('aria-current', 'page');
    } else {
      item.removeAttribute('aria-current');
    }
  });

  // Show/hide pages
  qsa('.page').forEach((p) => p.classList.remove('active'));
  const pageEl = el('page' + capitalize(page));
  if (pageEl) pageEl.classList.add('active');

  // Update breadcrumb
  updateBreadcrumb();

  // Update topbar actions visibility (only show on people page)
  const topbarActions = qs('.topbar-actions');
  if (page === 'people') {
    topbarActions.classList.remove('hidden');
  } else {
    topbarActions.classList.add('hidden');
  }

  // Close mobile sidebar
  closeSidebar();
}

function capitalize(str) {
  return str.charAt(0).toUpperCase() + str.slice(1);
}

function updateBreadcrumb() {
  const bc = el('breadcrumb');
  const page = state.currentPage;
  const labels = {
    people: 'People',
    collections: 'Collections',
    search: 'Find Person',
    sort: 'Sort Job',
    share: 'Sharing',
  };

  let html = '';

  if (state.activeCollection) {
    html += `<span class="breadcrumb-item">${escapeHtml(state.activeCollection.name)}</span>`;
    html += '<span class="breadcrumb-sep">/</span>';
  }

  html += `<span class="breadcrumb-item">${labels[page] || page}</span>`;
  bc.innerHTML = html;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// ---------------------------------------------------
//  Sidebar
// ---------------------------------------------------

function toggleSidebar() {
  const sidebar = el('sidebar');
  const overlay = el('sidebarOverlay');
  const isOpen = sidebar.classList.toggle('open');
  overlay.classList.toggle('open', isOpen);
  // Prevent background scroll on mobile when sidebar is open
  if (isOpen) {
    document.body.style.overflow = 'hidden';
  } else {
    document.body.style.overflow = '';
  }
}

function closeSidebar() {
  el('sidebar').classList.remove('open');
  el('sidebarOverlay').classList.remove('open');
  document.body.style.overflow = '';
}

function toggleSidebarCollections() {
  state.sidebarCollectionsOpen = !state.sidebarCollectionsOpen;
  const toggle = el('collectionsToggle');
  const list = el('sidebarCollections');
  toggle.classList.toggle('collapsed', !state.sidebarCollectionsOpen);
  toggle.setAttribute('aria-expanded', String(state.sidebarCollectionsOpen));
  list.classList.toggle('collapsed', !state.sidebarCollectionsOpen);
}

function renderSidebarCollections() {
  const list = el('sidebarCollections');
  list.innerHTML = '';

  if (state.collections.length === 0) {
    const emptyMsg = document.createElement('div');
    emptyMsg.className = 'sidebar-collection-empty';
    emptyMsg.textContent = 'No collections added';
    list.appendChild(emptyMsg);
  }

  state.collections.forEach((collection) => {
    const btn = document.createElement('button');
    btn.className = 'scol-item';
    btn.setAttribute('role', 'listitem');
    if (state.activeCollection && state.activeCollection.id === collection.id) {
      btn.classList.add('active');
      btn.setAttribute('aria-current', 'true');
    }
    btn.addEventListener('click', () => {
      setActiveCollection(collection.id).catch(showError);
    });

    const dot = document.createElement('span');
    dot.className = 'scol-dot';
    dot.setAttribute('aria-hidden', 'true');

    const name = document.createElement('span');
    name.className = 'scol-name';
    name.textContent = collection.name;
    name.title = collection.name;

    const count = document.createElement('span');
    count.className = 'scol-count';
    count.textContent = collection.person_count;

    btn.appendChild(dot);
    btn.appendChild(name);
    btn.appendChild(count);
    list.appendChild(btn);
  });

  // Set max-height for animation
  if (state.sidebarCollectionsOpen) {
    list.style.maxHeight = list.scrollHeight + 'px';
  }
}

// ---------------------------------------------------
//  Collections
// ---------------------------------------------------

async function loadCollections() {
  state.collections = await fetchJSON('/api/collections');
  state.activeCollection = await fetchJSON('/api/collections/active');
  renderCollections();
  renderSidebarCollections();
  updateBreadcrumb();
}

function renderCollections() {
  const list = el('collectionsList');
  const emptyState = el('collectionsEmpty');
  list.innerHTML = '';

  // Show/hide empty state
  if (state.collections.length === 0) {
    emptyState.classList.remove('hidden');
    return;
  }
  emptyState.classList.add('hidden');

  state.collections.forEach((collection) => {
    const item = document.createElement('div');
    item.className = 'col-item';
    if (state.activeCollection && state.activeCollection.id === collection.id) {
      item.classList.add('active');
    }
    item.addEventListener('click', () => setActiveCollection(collection.id).catch(showError));

    const info = document.createElement('div');
    info.className = 'col-info';
    const title = document.createElement('strong');
    title.textContent = collection.name;
    const meta = document.createElement('span');
    meta.textContent = `${collection.person_count} people \u00b7 ${collection.image_count} images`;
    info.appendChild(title);
    info.appendChild(meta);
    item.appendChild(info);

    if (state.ownerMode && state.activeCollection && state.activeCollection.id === collection.id) {
      const actions = document.createElement('div');
      actions.className = 'col-actions';
      const removeBtn = document.createElement('button');
      removeBtn.className = 'btn btn-sm btn-danger';
      removeBtn.textContent = 'Remove';
      removeBtn.addEventListener('click', (event) => {
        event.stopPropagation();
        removeCollection(collection.id, collection.name).catch(showError);
      });
      actions.appendChild(removeBtn);
      item.appendChild(actions);
    }

    list.appendChild(item);
  });
}

async function setActiveCollection(collectionId) {
  // Show loading feedback
  showLoadingBar('peopleLoading');

  await fetchJSON('/api/collections/active', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id: collectionId }),
  });
  await loadCollections();
  await loadPeople();

  hideLoadingBar('peopleLoading');
}

async function addCollection() {
  const path = el('collectionPath').value.trim();
  if (!path) return;
  await fetchJSON('/api/collections', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  });
  el('collectionPath').value = '';
  await loadCollections();
  await loadPeople();
  showToast('Collection added', { type: 'success' });
}

async function removeCollection(collectionId, name) {
  const confirmed = window.confirm(`Remove collection "${name}" from the list?`);
  if (!confirmed) return;
  await fetchJSON(`/api/collections/${collectionId}`, { method: 'DELETE' });
  await loadCollections();
  await loadPeople();
  showToast('Collection removed');
}

// ---------------------------------------------------
//  Loading Helpers
// ---------------------------------------------------

function showLoadingBar(id) {
  const bar = el(id);
  if (bar) bar.classList.remove('hidden');
}

function hideLoadingBar(id) {
  const bar = el(id);
  if (bar) bar.classList.add('hidden');
}

/** Render skeleton placeholder cards into a grid */
function renderSkeletons(gridEl, count) {
  gridEl.innerHTML = '';
  for (let i = 0; i < count; i++) {
    const card = document.createElement('div');
    card.className = 'skeleton-card';
    card.innerHTML = `
      <div class="skeleton-img"></div>
      <div class="skeleton-text">
        <div class="skeleton-line"></div>
        <div class="skeleton-line"></div>
      </div>
    `;
    gridEl.appendChild(card);
  }
}

// ---------------------------------------------------
//  Settings
// ---------------------------------------------------

async function loadSettings() {
  const settings = await fetchJSON('/api/settings');
  if (settings.last_input_folder) {
    el('inputFolder').value = settings.last_input_folder;
  }
  if (settings.last_output_folder) {
    el('outputFolder').value = settings.last_output_folder;
  }
}

// ---------------------------------------------------
//  People Grid
// ---------------------------------------------------

async function loadPeople() {
  if (!state.activeCollection) {
    state.people = [];
    renderPeople();
    return;
  }

  // Show skeleton loading
  const grid = el('peopleGrid');
  const empty = el('peopleEmpty');
  empty.classList.add('hidden');
  renderSkeletons(grid, 8);
  showLoadingBar('peopleLoading');

  const sort = el('sortMode').value;
  state.people = await fetchJSON(`/api/people?sort=${sort}`);

  hideLoadingBar('peopleLoading');
  renderPeople();
}

function renderPeople() {
  const grid = el('peopleGrid');
  const empty = el('peopleEmpty');
  grid.innerHTML = '';

  if (!state.activeCollection || state.people.length === 0) {
    empty.classList.remove('hidden');
    const h3 = empty.querySelector('h3');
    const p = empty.querySelector('p');
    if (state.activeCollection && state.people.length === 0) {
      h3.textContent = 'No people found';
      p.textContent = 'This collection doesn\'t have any recognized people yet.';
    } else {
      h3.textContent = 'No people yet';
      p.textContent = 'Select a collection from the sidebar to browse the people in your photos.';
    }
    return;
  }
  empty.classList.add('hidden');

  state.people.forEach((person) => {
    const card = document.createElement('div');
    card.className = 'person-card';

    // Vary card size based on photo count
    if (person.count >= 20) {
      card.classList.add('size-lg');
    } else if (person.count >= 5) {
      card.classList.add('size-md');
    } else {
      card.classList.add('size-sm');
    }

    card.addEventListener('click', () => openPersonDrawer(person.id));

    // Image wrapper
    const imgWrap = document.createElement('div');
    imgWrap.className = 'person-card-img';

    const img = document.createElement('img');
    if (person.representative && state.activeCollection) {
      if (person.id === 'unmatched') {
        img.src = `/media/${state.activeCollection.id}/${person.id}/${person.representative}`;
      } else {
        img.src = `/face-rep/${state.activeCollection.id}/${person.id}?v=${Date.now()}`;
      }
    }
    img.alt = `Face of ${person.label}`;
    img.loading = 'lazy';

    // Handle broken images gracefully
    img.addEventListener('error', () => {
      img.style.display = 'none';
      const fallback = document.createElement('div');
      fallback.className = 'img-fallback';
      fallback.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="8" r="4"/><path d="M5 20c0-4.418 3.134-8 7-8s7 3.582 7 8"/></svg>';
      imgWrap.appendChild(fallback);
    });

    imgWrap.appendChild(img);

    // Body
    const body = document.createElement('div');
    body.className = 'person-card-body';

    const nameEl = document.createElement('div');
    nameEl.className = 'person-card-name';
    nameEl.textContent = person.label;
    nameEl.title = person.label;

    const countEl = document.createElement('div');
    countEl.className = 'person-card-count';
    countEl.textContent = `${person.count} photo${person.count !== 1 ? 's' : ''}`;

    const sourceEl = document.createElement('span');
    sourceEl.className = 'person-card-source';
    sourceEl.textContent = person.representative_source || '';

    body.appendChild(nameEl);
    body.appendChild(countEl);
    if (person.representative_source) {
      body.appendChild(sourceEl);
    }

    // Share link button on card
    const link = state.shares.people[person.id];
    if (link) {
      const linkWrap = document.createElement('div');
      linkWrap.className = 'person-card-link';
      const linkBtn = document.createElement('button');
      linkBtn.className = 'btn btn-sm btn-outline';
      linkBtn.textContent = 'Copy link';
      linkBtn.addEventListener('click', (event) => {
        event.stopPropagation();
        copyText(link);
        showToast('Link copied', { type: 'success' });
      });
      linkWrap.appendChild(linkBtn);
      body.appendChild(linkWrap);
    }

    card.appendChild(imgWrap);
    card.appendChild(body);
    grid.appendChild(card);
  });
}

// ---------------------------------------------------
//  Person Detail Drawer
// ---------------------------------------------------

function openPersonDrawer(personId) {
  state.activePerson = personId;
  const drawer = el('personDrawer');
  const overlay = el('drawerOverlay');
  drawer.classList.add('open');
  drawer.setAttribute('aria-hidden', 'false');
  overlay.classList.add('open');

  // Prevent background scroll
  document.body.classList.add('drawer-open');

  loadPersonDetail(personId).catch(showError);
}

function closePersonDrawer() {
  const drawer = el('personDrawer');
  drawer.classList.remove('open');
  drawer.setAttribute('aria-hidden', 'true');
  el('drawerOverlay').classList.remove('open');

  // Restore background scroll
  document.body.classList.remove('drawer-open');

  state.activePerson = null;
}

async function loadPersonDetail(personId) {
  if (!state.activeCollection) return;
  state.activePerson = personId;
  const payload = await fetchJSON(`/api/person/${personId}?page=1&page_size=80`);

  const person = state.people.find((item) => item.id === personId);

  // Update drawer header
  el('drawerPersonName').textContent = person ? person.label : personId;
  el('drawerMeta').textContent = `${payload.total} images in ${personId}`;
  el('personLabel').value = person ? person.label : personId;

  // Render images
  const imagesGrid = el('personImages');
  imagesGrid.innerHTML = '';

  if (payload.images.length === 0) {
    const emptyMsg = document.createElement('p');
    emptyMsg.style.cssText = 'text-align:center;color:var(--text-muted);padding:32px 0;font-size:14px;';
    emptyMsg.textContent = 'No images found for this person.';
    imagesGrid.appendChild(emptyMsg);
    return;
  }

  payload.images.forEach((filename) => {
    const img = document.createElement('img');
    const useCrop = state.cropMode && personId !== 'unmatched';
    const base = useCrop ? 'face' : 'media';
    img.src = `/${base}/${state.activeCollection.id}/${personId}/${filename}`;
    img.alt = filename;
    img.loading = 'lazy';

    // Handle broken image
    img.addEventListener('error', () => {
      img.style.opacity = '0.3';
      img.title = 'Image not found';
    });

    if (state.ownerMode) {
      img.title = 'Click to set as representative';
      img.classList.add('owner-selectable');
      img.addEventListener('click', () => setRepresentative(personId, filename));
    } else {
      img.title = filename;
    }

    imagesGrid.appendChild(img);
  });
}

async function saveLabel() {
  if (!state.ownerMode || !state.activePerson) return;
  const label = el('personLabel').value.trim();
  if (!label) return;
  await fetchJSON(`/api/person/${state.activePerson}/label`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ label }),
  });
  await loadPeople();
  el('drawerPersonName').textContent = label;
  showToast('Label saved', { type: 'success' });
}

async function setRepresentative(personId, filename) {
  if (!state.ownerMode) return;
  await fetchJSON(`/api/person/${personId}/representative`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ filename }),
  });
  await loadPeople();
  showToast('Representative updated', { type: 'success' });
}

// ---------------------------------------------------
//  Sort Job
// ---------------------------------------------------

async function startJob() {
  if (!state.ownerMode) return;
  const inputFolder = el('inputFolder').value.trim();
  const outputFolder = el('outputFolder').value.trim();
  if (!inputFolder || !outputFolder) {
    showToast('Please fill in both input and output folder paths.', { type: 'error' });
    return;
  }

  const response = await fetchJSON('/api/jobs/sort', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ input_folder: inputFolder, output_folder: outputFolder }),
  });
  state.currentJobId = response.job_id;
  updateJobState('running', `Job ${state.currentJobId} running...`);
  pollJob();
}

function updateJobState(status, text) {
  const dot = qs('.status-dot', el('jobState'));
  const textEl = el('jobStateText');
  if (dot) {
    dot.className = 'status-dot';
    if (status === 'running') dot.classList.add('running');
    else if (status === 'done') dot.classList.add('done');
    else dot.classList.add('idle');
  }
  if (textEl) textEl.textContent = text;
}

async function pollJob() {
  if (!state.currentJobId) return;
  const payload = await fetchJSON(`/api/jobs/${state.currentJobId}`);
  const isDone = payload.status !== 'running';
  updateJobState(isDone ? 'done' : 'running', `Job status: ${payload.status}`);
  el('jobLogs').textContent = payload.logs.join('\n');
  if (!isDone) {
    setTimeout(pollJob, 2000);
  }
}

// ---------------------------------------------------
//  Search
// ---------------------------------------------------

async function runSearch() {
  if (!state.activeCollection) {
    showToast('Select a collection first', { type: 'error' });
    return;
  }
  const fileInput = el('searchImage');
  if (!fileInput.files.length) {
    showToast('Choose an image to search', { type: 'error' });
    return;
  }

  const resultEl = el('searchResult');
  resultEl.innerHTML = '<div class="loading-bar"></div>';

  const form = new FormData();
  form.append('image', fileInput.files[0]);

  const response = await fetch('/api/search', { method: 'POST', body: form });
  const payload = await response.json();

  if (!response.ok) {
    resultEl.innerHTML = `<div class="search-result-empty"><p>${escapeHtml(payload.error || 'Search failed')}</p></div>`;
    return;
  }

  if (!payload.match) {
    resultEl.innerHTML = `
      <div class="search-result-empty">
        <svg viewBox="0 0 40 40" fill="none" aria-hidden="true">
          <circle cx="17" cy="17" r="12" stroke="var(--text-muted)" stroke-width="2" />
          <path d="M26 26l8 8" stroke="var(--text-muted)" stroke-width="2" stroke-linecap="round" />
          <path d="M13 17h8" stroke="var(--text-muted)" stroke-width="2" stroke-linecap="round" />
        </svg>
        <p>No matching person found in this collection.</p>
      </div>`;
    return;
  }

  const match = payload.match;
  const confidence = (match.confidence * 100).toFixed(1);
  const badgeClass = match.confidence >= 0.7 ? 'high' : match.confidence >= 0.4 ? 'medium' : 'low';

  let html = `
    <div class="search-match-card fade-in">
      <div class="match-header">
        <span class="match-person">${escapeHtml(match.person_folder)}</span>
        <span class="match-badge ${badgeClass}">${confidence}% match</span>
      </div>
      <div class="match-detail">${match.match_count} matching face(s) found</div>
    </div>`;

  if (payload.top_matches && payload.top_matches.length) {
    html += '<div class="search-top-matches fade-in"><h4>All matches</h4>';
    payload.top_matches.forEach((item, index) => {
      const score = (item.avg_similarity * 100).toFixed(1);
      html += `
        <div class="top-match-item">
          <span class="match-rank">${index + 1}.</span>
          <span class="match-folder">${escapeHtml(item.folder)}</span>
          <span class="match-score">${score}%</span>
        </div>`;
    });
    html += '</div>';
  }

  resultEl.innerHTML = html;
}

// ---------------------------------------------------
//  Search Image Preview
// ---------------------------------------------------

function showSearchPreview(file) {
  const preview = el('searchPreview');
  const img = el('searchPreviewImg');
  if (!file) {
    preview.classList.remove('visible');
    return;
  }
  const reader = new FileReader();
  reader.onload = (e) => {
    img.src = e.target.result;
    preview.classList.add('visible');
  };
  reader.readAsDataURL(file);
}

// ---------------------------------------------------
//  Sharing
// ---------------------------------------------------

async function loadShares() {
  state.shares = await fetchJSON('/api/shares');
  renderShares();
  renderPeople();
}

function renderShares() {
  const container = el('shareLinks');
  const emptyState = el('shareEmpty');
  const statusEl = el('shareStatus');
  container.innerHTML = '';

  if (!state.shares.collection_link) {
    if (emptyState) emptyState.classList.remove('hidden');
    statusEl.classList.add('hidden');
    return;
  }

  if (emptyState) emptyState.classList.add('hidden');
  statusEl.classList.remove('hidden');
  statusEl.textContent = 'Drive links ready.';

  const row = document.createElement('div');
  row.className = 'share-link-row';
  const label = document.createElement('span');
  label.textContent = 'Collection link';
  const button = document.createElement('button');
  button.className = 'btn btn-sm btn-outline';
  button.textContent = 'Copy';
  button.addEventListener('click', () => {
    copyText(state.shares.collection_link);
    showToast('Link copied', { type: 'success' });
  });
  row.appendChild(label);
  row.appendChild(button);
  container.appendChild(row);
}

async function uploadDrive(mode) {
  const statusEl = el('shareStatus');
  const emptyState = el('shareEmpty');
  if (emptyState) emptyState.classList.add('hidden');
  statusEl.classList.remove('hidden');
  statusEl.textContent = 'Uploading to Google Drive...';

  const response = await fetchJSON('/api/drive/upload', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode }),
  });
  statusEl.textContent = `Upload complete. ${response.unique_images_uploaded} images uploaded, ${response.people_count} people linked.`;
  await loadShares();
}

// ---------------------------------------------------
//  Owner Mode
// ---------------------------------------------------

function setOwnerMode(enabled) {
  state.ownerMode = enabled;

  // Toggle body class for CSS-driven visibility
  document.body.classList.toggle('owner-mode', enabled);

  // Disable form elements when not in owner mode
  el('startJob').disabled = !enabled;

  // If we're on an owner-only page and owner mode is turned off, navigate away
  if (!enabled && (state.currentPage === 'sort' || state.currentPage === 'share')) {
    navigateTo('people');
  }

  // Update job state message only if no job is running
  if (!state.currentJobId) {
    const statusText = enabled ? 'Owner mode enabled' : 'No job running.';
    updateJobState('idle', statusText);
  }

  // Re-render collections to show/hide remove buttons
  renderCollections();

  // Re-render person detail if open
  if (state.activePerson) {
    loadPersonDetail(state.activePerson).catch(showError);
  }
}

// ---------------------------------------------------
//  Utility
// ---------------------------------------------------

function copyText(text) {
  navigator.clipboard.writeText(text).catch(() => {});
}

// ---------------------------------------------------
//  Event Wiring
// ---------------------------------------------------

function wireEvents() {
  // Sidebar navigation
  qsa('.nav-item').forEach((item) => {
    item.addEventListener('click', () => {
      const page = item.dataset.nav;
      if (page) navigateTo(page);
    });
  });

  // Hamburger menu
  el('hamburgerBtn').addEventListener('click', toggleSidebar);
  el('sidebarOverlay').addEventListener('click', closeSidebar);

  // Sidebar collections toggle
  el('collectionsToggle').addEventListener('click', toggleSidebarCollections);

  // Collections
  el('addCollection').addEventListener('click', () => addCollection().catch(showError));

  // Allow Enter key in collection path input
  el('collectionPath').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      addCollection().catch(showError);
    }
  });

  // People
  el('refreshPeople').addEventListener('click', () => {
    const btn = el('refreshPeople');
    btn.classList.add('loading');
    loadPeople()
      .catch(showError)
      .finally(() => btn.classList.remove('loading'));
  });
  el('sortMode').addEventListener('change', () => loadPeople().catch(showError));

  // Person detail drawer
  el('drawerClose').addEventListener('click', closePersonDrawer);
  el('drawerOverlay').addEventListener('click', closePersonDrawer);

  el('saveLabel').addEventListener('click', () => saveLabel().catch(showError));

  // Allow Enter key in person label input
  el('personLabel').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      saveLabel().catch(showError);
    }
  });

  el('cropMode').addEventListener('change', (event) => {
    state.cropMode = event.target.checked;
    if (state.activePerson) {
      loadPersonDetail(state.activePerson).catch(showError);
    }
  });

  // Browse buttons (native folder picker)
  document.querySelectorAll('.btn-browse').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const targetId = btn.getAttribute('data-target');
      const title = btn.getAttribute('data-title') || 'Select Folder';
      btn.disabled = true;
      btn.textContent = 'Opening...';
      try {
        const result = await fetchJSON('/api/pick-folder', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title }),
        });
        if (result.path) {
          el(targetId).value = result.path;
          el(targetId).dispatchEvent(new Event('input'));
        }
      } catch (err) {
        showToast('Could not open folder picker', { type: 'error' });
      } finally {
        btn.disabled = false;
        btn.innerHTML = '<svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16" aria-hidden="true"><path d="M2 6a2 2 0 012-2h5l2 2h5a2 2 0 012 2v6a2 2 0 01-2 2H4a2 2 0 01-2-2V6z"/></svg> Browse';
      }
    });
  });

  // Sort job
  el('startJob').addEventListener('click', () => startJob().catch(showError));

  // Search
  el('runSearch').addEventListener('click', () => runSearch().catch(showError));

  // File upload: update label text and show preview
  el('searchImage').addEventListener('change', (event) => {
    const file = event.target.files[0];
    el('fileUploadText').textContent = file ? file.name : 'Choose an image...';
    showSearchPreview(file);
  });

  // Owner mode
  el('ownerMode').addEventListener('change', (event) => setOwnerMode(event.target.checked));

  // Sharing
  el('uploadGallery').addEventListener('click', () => uploadDrive('gallery').catch(showError));
  el('uploadPeople').addEventListener('click', () => uploadDrive('people').catch(showError));

  // Keyboard shortcuts
  document.addEventListener('keydown', (event) => {
    // Escape closes drawers/modals
    if (event.key === 'Escape') {
      if (el('personDrawer').classList.contains('open')) {
        closePersonDrawer();
        return;
      }
      if (el('sidebar').classList.contains('open')) {
        closeSidebar();
        return;
      }
    }
  });

  // Trap focus in drawer when open (basic implementation)
  el('personDrawer').addEventListener('keydown', (event) => {
    if (event.key === 'Tab') {
      const drawer = el('personDrawer');
      const focusable = drawer.querySelectorAll(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];

      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  });
}

// ---------------------------------------------------
//  Init
// ---------------------------------------------------

async function init() {
  wireEvents();
  setOwnerMode(false);
  navigateTo('people');

  try {
    await loadSettings();
  } catch (e) {
    // Settings are optional, don't fail startup
  }

  try {
    await loadCollections();
    await loadShares();
    await loadPeople();
  } catch (e) {
    showError(e);
  }
}

init();
