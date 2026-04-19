async function loadPortalConfig() {
  const response = await fetch("/api/event");
  if (!response.ok) {
    throw new Error(`Config request failed with ${response.status}`);
  }

  return response.json();
}

function renderConfig(config) {
  const eventName = document.getElementById("eventName");
  const eventMeta = document.getElementById("eventMeta");
  const portalStatus = document.getElementById("portalStatus");

  eventName.textContent = config.event_name || "Face Gallery Portal";
  eventMeta.textContent = config.event_date
    ? `Published for ${config.event_date}. Guests can search with a selfie and request access after approval.`
    : "Guests can search with a selfie and request access after approval.";

  const countLabel =
    config.published_people_count === 1
      ? "1 published person"
      : `${config.published_people_count} published people`;

  portalStatus.innerHTML = `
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

loadPortalConfig().then(renderConfig).catch((error) => {
  const eventName = document.getElementById("eventName");
  const eventMeta = document.getElementById("eventMeta");
  eventName.textContent = "Portal configuration error";
  eventMeta.textContent = error.message;
});
