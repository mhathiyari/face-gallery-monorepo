let portalConfig = null;
let selectedMatch = null;
let searchPreviewUrl = null;

const state = {
  searchFile: null,
};

const eventNameEl = document.getElementById("eventName");
const eventMetaEl = document.getElementById("eventMeta");
const portalStatusEl = document.getElementById("portalStatus");
const searchFormEl = document.getElementById("searchForm");
const searchFileEl = document.getElementById("searchFile");
const searchFileLabelEl = document.getElementById("searchFileLabel");
const searchPreviewEl = document.getElementById("searchPreview");
const searchPreviewImageEl = document.getElementById("searchPreviewImage");
const searchButtonEl = document.getElementById("searchButton");
const searchStatusEl = document.getElementById("searchStatus");
const matchesSectionEl = document.getElementById("matchesSection");
const matchesListEl = document.getElementById("matchesList");
const claimSectionEl = document.getElementById("claimSection");
const claimFormEl = document.getElementById("claimForm");
const claimPersonIdEl = document.getElementById("claimPersonId");
const claimIntroEl = document.getElementById("claimIntro");
const claimButtonEl = document.getElementById("claimButton");
const claimStatusEl = document.getElementById("claimStatus");
const claimConfirmationEl = document.getElementById("claimConfirmation");
const claimConfirmationLeadEl = document.getElementById("claimConfirmationLead");
const claimConfirmationEmailEl = document.getElementById("claimConfirmationEmail");
const claimConfirmationIdEl = document.getElementById("claimConfirmationId");

async function getJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `Request failed with ${response.status}`);
  }
  return payload;
}

function renderConfig(config) {
  eventNameEl.textContent = config.event_name || "Face Gallery Portal";
  eventMetaEl.textContent = config.event_date
    ? `Published for ${config.event_date}. Upload a selfie, review matches, and request access after approval.`
    : "Upload a selfie, review matches, and request access after approval.";

  const countLabel =
    config.published_people_count === 1
      ? "1 published person"
      : `${config.published_people_count} published people`;

  portalStatusEl.innerHTML = `
    <div>
      <dt>Published</dt>
      <dd>${countLabel}</dd>
    </div>
    <div>
      <dt>Collection</dt>
      <dd>${config.collection_id || "Unknown collection"}</dd>
    </div>
  `;
}

function setSearchStatus(message, tone = "neutral") {
  searchStatusEl.textContent = message;
  searchStatusEl.dataset.tone = tone;
}

function setClaimStatus(message, tone = "neutral") {
  claimStatusEl.textContent = message;
  claimStatusEl.dataset.tone = tone;
}

function setMatchesHidden(hidden) {
  matchesSectionEl.classList.toggle("hidden", hidden);
}

function setClaimHidden(hidden) {
  claimSectionEl.classList.toggle("hidden", hidden);
}

function setConfirmationHidden(hidden) {
  claimConfirmationEl.classList.toggle("hidden", hidden);
}

function allPeopleMatches() {
  if (!portalConfig || !Array.isArray(portalConfig.people)) {
    return [];
  }

  return portalConfig.people.map((person) => ({
    person_id: person.id,
    label: person.label || person.id,
    thumbnail_url: person.thumbnail_url || `/api/thumbnails/${person.id}`,
    hit_count: null,
  }));
}

function showPreview(file) {
  if (searchPreviewUrl) {
    URL.revokeObjectURL(searchPreviewUrl);
    searchPreviewUrl = null;
  }

  if (!file) {
    searchPreviewImageEl.removeAttribute("src");
    searchPreviewEl.classList.add("hidden");
    return;
  }

  searchPreviewUrl = URL.createObjectURL(file);
  searchPreviewImageEl.src = searchPreviewUrl;
  searchPreviewEl.classList.remove("hidden");
}

function selectMatch(match) {
  selectedMatch = match;
  claimPersonIdEl.value = match.person_id;
  claimIntroEl.textContent = `Request access for ${match.label}.`;
  setClaimHidden(false);
  setConfirmationHidden(true);

  for (const card of matchesListEl.querySelectorAll(".match-card")) {
    card.classList.toggle("is-selected", card.dataset.personId === match.person_id);
  }
}

function renderMatches(matches) {
  matchesListEl.innerHTML = "";

  if (!matches.length) {
    matchesListEl.innerHTML = `
      <article class="empty-state">
        <h3>No matches found</h3>
        <p>Try a clearer front-facing photo with one visible face.</p>
      </article>
    `;
    setMatchesHidden(false);
    setClaimHidden(true);
    setConfirmationHidden(true);
    return;
  }

  for (const match of matches) {
    const card = document.createElement("article");
    card.className = "match-card";
    card.dataset.personId = match.person_id;
    const scoreLine =
      typeof match.hit_count === "number"
        ? `<p class="match-score">Hit count: ${match.hit_count}</p>`
        : `<p class="match-score">Manual selection</p>`;
    card.innerHTML = `
      <img src="${match.thumbnail_url}" alt="${match.label}" class="match-thumb" />
      <div class="match-body">
        <h3>${match.label}</h3>
        <p class="match-meta">${match.person_id}</p>
        ${scoreLine}
      </div>
      <button type="button" class="secondary-button">Select</button>
    `;
    card.querySelector("button").addEventListener("click", () => selectMatch(match));
    matchesListEl.appendChild(card);
  }

  setMatchesHidden(false);
  selectMatch(matches[0]);
}

async function loadPortalConfig() {
  portalConfig = await getJson("/api/event");
  renderConfig(portalConfig);
}

searchFileEl.addEventListener("change", () => {
  const [file] = searchFileEl.files || [];
  state.searchFile = file || null;
  searchFileLabelEl.textContent = file ? file.name : "Choose a selfie or portrait";
  showPreview(state.searchFile);
  setConfirmationHidden(true);
});

searchFormEl.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!state.searchFile) {
    setSearchStatus("Choose an image before searching.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", state.searchFile);

  searchButtonEl.disabled = true;
  setSearchStatus("Searching published faces…");
  setClaimStatus("");
  setConfirmationHidden(true);

  try {
    const result = await getJson("/api/search", {
      method: "POST",
      body: formData,
    });
    if (result.match_count) {
      renderMatches(result.matches || []);
      setSearchStatus(
        `Found ${result.match_count} likely match${result.match_count === 1 ? "" : "es"}.`
      );
    } else {
      renderMatches(allPeopleMatches());
      setSearchStatus(
        "No confident match was found. Browse the full thumbnail gallery below and choose yourself manually.",
        "error"
      );
    }
  } catch (error) {
    const fallbackMatches = allPeopleMatches();
    if (
      fallbackMatches.length &&
      /No face detected|empty|Portal embedding provider/i.test(error.message)
    ) {
      renderMatches(fallbackMatches);
      setSearchStatus(
        `${error.message} Showing the full thumbnail gallery instead so you can choose manually.`,
        "error"
      );
    } else {
      setSearchStatus(error.message, "error");
      setMatchesHidden(true);
      setClaimHidden(true);
      setConfirmationHidden(true);
    }
  } finally {
    searchButtonEl.disabled = false;
  }
});

claimFormEl.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!selectedMatch) {
    setClaimStatus("Choose a match before submitting a claim.", "error");
    return;
  }

  claimButtonEl.disabled = true;
  setClaimStatus("Submitting claim…");

  try {
    const payload = {
      person_id: claimPersonIdEl.value,
      name: document.getElementById("claimName").value.trim(),
      email: document.getElementById("claimEmail").value.trim(),
      message: document.getElementById("claimMessage").value.trim(),
    };

    const result = await getJson("/api/claims", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    claimFormEl.reset();
    claimPersonIdEl.value = selectedMatch.person_id;
    claimConfirmationLeadEl.textContent = `Your request is submitted. You'll get an email when the host reviews access for ${selectedMatch.label}.`;
    claimConfirmationEmailEl.textContent = payload.email;
    claimConfirmationIdEl.textContent = `#${result.claim.claim_id}`;
    setClaimHidden(true);
    setConfirmationHidden(false);
    setClaimStatus("");
  } catch (error) {
    setClaimStatus(error.message, "error");
  } finally {
    claimButtonEl.disabled = false;
  }
});

loadPortalConfig().catch((error) => {
  eventNameEl.textContent = "Portal configuration error";
  eventMetaEl.textContent = error.message;
  setSearchStatus("The event configuration could not be loaded.", "error");
});
