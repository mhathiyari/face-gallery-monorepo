let portalConfig = null;
let adminToken = "";
let adminStatusFilter = "pending";

const eventNameEl = document.getElementById("eventName");
const eventMetaEl = document.getElementById("eventMeta");
const portalStatusEl = document.getElementById("portalStatus");
const adminFormEl = document.getElementById("adminForm");
const adminTokenEl = document.getElementById("adminToken");
const adminLoadButtonEl = document.getElementById("adminLoadButton");
const adminStatusEl = document.getElementById("adminStatus");
const adminFiltersEl = document.getElementById("adminFilters");
const adminClaimsEl = document.getElementById("adminClaims");

async function getJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `Request failed with ${response.status}`);
  }
  return payload;
}

function renderConfig(config) {
  eventNameEl.textContent = `${config.event_name || "Face Gallery Portal"} Admin`;
  eventMetaEl.textContent = config.event_date
    ? `Published for ${config.event_date}. Review incoming claims and grant gallery access after approval.`
    : "Review incoming claims and grant gallery access after approval.";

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

function setAdminStatus(message, tone = "neutral") {
  adminStatusEl.textContent = message;
  adminStatusEl.dataset.tone = tone;
}

function adminHeaders() {
  return {
    "Content-Type": "application/json",
    "X-Admin-Token": adminToken,
  };
}

async function loadAdminClaims() {
  if (!adminToken) {
    setAdminStatus("Enter the admin token first.", "error");
    return;
  }

  adminLoadButtonEl.disabled = true;
  setAdminStatus("Loading claims…");

  try {
    const query =
      adminStatusFilter && adminStatusFilter !== "all"
        ? `/api/admin/claims?status=${encodeURIComponent(adminStatusFilter)}`
        : "/api/admin/claims";
    const result = await getJson(query, {
      headers: {
        "X-Admin-Token": adminToken,
      },
    });
    renderAdminClaims(result.claims || []);
    const filterLabel = adminStatusFilter === "all" ? "all" : adminStatusFilter;
    setAdminStatus(
      `Loaded ${result.claims.length} ${filterLabel} claim${result.claims.length === 1 ? "" : "s"}.`,
      "success"
    );
    adminFiltersEl.classList.remove("hidden");
  } catch (error) {
    adminClaimsEl.classList.add("hidden");
    adminClaimsEl.innerHTML = "";
    adminFiltersEl.classList.add("hidden");
    setAdminStatus(error.message, "error");
  } finally {
    adminLoadButtonEl.disabled = false;
  }
}

function renderAdminClaims(claims) {
  adminClaimsEl.innerHTML = "";
  adminClaimsEl.classList.remove("hidden");

  if (!claims.length) {
    adminClaimsEl.innerHTML = `
      <article class="empty-state">
        <h3>No claims found</h3>
        <p>There are no ${adminStatusFilter === "all" ? "" : `${adminStatusFilter} `}claim requests right now.</p>
      </article>
    `;
    return;
  }

  for (const claim of claims) {
    const card = document.createElement("article");
    card.className = "claim-card";
    const person = portalConfig?.people?.find((entry) => entry.id === claim.person_id);
    const thumbnailUrl = person?.thumbnail_url || `/api/thumbnails/${claim.person_id}`;
    const label = person?.label || claim.person_id;

    const shareUrlValue = claim.share_url || "";
    const decisionNoteValue = claim.decision_note || "";

    card.innerHTML = `
      <div class="claim-card__body">
        <div class="claim-card__header">
          <div class="claim-card__identity">
            <img src="${thumbnailUrl}" alt="${label}" class="claim-thumb" />
            <div>
              <h3>${claim.name}</h3>
              <p class="match-meta">${claim.person_id} • ${label} • ${claim.status}</p>
            </div>
          </div>
          <p class="match-meta">Claim #${claim.claim_id}</p>
        </div>

        <div class="claim-grid">
          <p><strong>Email:</strong> ${claim.email}</p>
          <p><strong>Created:</strong> ${claim.created_at}</p>
        </div>
        <p><strong>Message:</strong> ${claim.message || "(none)"}</p>

        <label class="field">
          <span>Optional share URL override</span>
          <input type="text" class="claim-share-url" value="${shareUrlValue}" placeholder="Leave blank to use Drive auto-share" />
        </label>

        <label class="field">
          <span>Decision note</span>
          <input type="text" class="claim-note" value="${decisionNoteValue}" placeholder="Optional note to include" />
        </label>

        <div class="claim-actions">
          <button type="button" class="primary-button claim-approve">Approve</button>
          <button type="button" class="secondary-button claim-reject">Reject</button>
        </div>
      </div>
    `;

    const approveButton = card.querySelector(".claim-approve");
    const rejectButton = card.querySelector(".claim-reject");
    const shareUrlInput = card.querySelector(".claim-share-url");
    const noteInput = card.querySelector(".claim-note");

    approveButton.addEventListener("click", async () => {
      await decideClaim({
        claimId: claim.claim_id,
        action: "approve",
        shareUrl: shareUrlInput.value.trim(),
        decisionNote: noteInput.value.trim(),
      });
    });

    rejectButton.addEventListener("click", async () => {
      await decideClaim({
        claimId: claim.claim_id,
        action: "reject",
        shareUrl: "",
        decisionNote: noteInput.value.trim(),
      });
    });

    adminClaimsEl.appendChild(card);
  }
}

async function decideClaim({ claimId, action, shareUrl, decisionNote }) {
  const endpoint = action === "approve" ? "approve" : "reject";
  setAdminStatus(`${action === "approve" ? "Approving" : "Rejecting"} claim #${claimId}…`);

  try {
    const payload = {};
    if (decisionNote) {
      payload.decision_note = decisionNote;
    }
    if (action === "approve" && shareUrl) {
      payload.share_url = shareUrl;
    }

    await getJson(`/api/admin/claims/${claimId}/${endpoint}`, {
      method: "POST",
      headers: adminHeaders(),
      body: JSON.stringify(payload),
    });
    setAdminStatus(`Claim #${claimId} ${action}d.`, "success");
    await loadAdminClaims();
  } catch (error) {
    setAdminStatus(error.message, "error");
  }
}

async function loadPortalConfig() {
  portalConfig = await getJson("/api/event");
  renderConfig(portalConfig);
}

adminFormEl.addEventListener("submit", async (event) => {
  event.preventDefault();
  adminToken = adminTokenEl.value.trim();
  adminStatusFilter = "pending";
  for (const chip of adminFiltersEl.querySelectorAll(".filter-chip")) {
    chip.classList.toggle("is-active", chip.dataset.status === adminStatusFilter);
  }
  await loadAdminClaims();
});

for (const chip of adminFiltersEl.querySelectorAll(".filter-chip")) {
  chip.addEventListener("click", async () => {
    if (!adminToken) {
      setAdminStatus("Enter the admin token first.", "error");
      return;
    }
    adminStatusFilter = chip.dataset.status || "pending";
    for (const peer of adminFiltersEl.querySelectorAll(".filter-chip")) {
      peer.classList.toggle("is-active", peer === chip);
    }
    await loadAdminClaims();
  });
}

loadPortalConfig().catch((error) => {
  eventNameEl.textContent = "Portal configuration error";
  eventMetaEl.textContent = error.message;
  setAdminStatus("The event configuration could not be loaded.", "error");
});
