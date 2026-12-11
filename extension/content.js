// Update SELECTORS when LinkedIn changes its markup. Use data-testid-style hooks, never the
// hashed classes (e.g. "be17bb20 f6555255") — those rotate every LinkedIn deploy.
// The /demo page uses ".feed-shared-update-v2__description".
const SELECTORS = [
  '[data-testid="expandable-text-box"]', // LinkedIn feed markup as of 2026-09
  ".feed-shared-update-v2__description",
  ".update-components-text",
  '[data-test-id="main-feed-activity-card__commentary"]',
];
const ANY = SELECTORS.join(",");
const LABELS = {
  pending: "Checking…",
  likely_ai: "Likely AI",
  uncertain: "Uncertain",
  likely_human: "Likely human",
  too_short: "Too short",
  offline: "Detector offline",
};
const cache = new Map(); // post text -> Promise<result>
const seen = new WeakSet();

function score(text) {
  // After the extension is reloaded, this tab's old script throws *synchronously* from sendMessage
  // ("Extension context invalidated"); wrapping it turns that into a rejection the .catch in scan() sees.
  if (!cache.has(text)) cache.set(text, Promise.resolve().then(() => chrome.runtime.sendMessage({ type: "score", text })));
  return cache.get(text);
}

function render(pill, r) {
  pill.className = `ratai-pill ratai-${r.verdict}`;
  pill.textContent =
    r.verdict === "likely_ai" ? `${LABELS.likely_ai} ${Math.round(r.p_ai * 100)}%` : LABELS[r.verdict] ?? r.verdict;
  pill.title = (r.reasons || []).join("\n");
}

// Feed: comments sit in a "commentList" box *inside* the post's listitem.
// Single-post page (/feed/update/...): the whole page is the "commentList" box, the post is a listitem
// inside it and comments have no listitem. So it's a comment unless its commentList box wraps its listitem.
function isComment(el) {
  const list = el.closest('[data-testid*="commentList"]');
  const item = el.closest('[role="listitem"]');
  return !!list && !(item && list.contains(item));
}

function scan() {
  for (const el of document.querySelectorAll(ANY)) {
    if (seen.has(el) || el.parentElement?.closest(ANY)) continue; // only outermost match
    if (isComment(el)) continue; // posts only, not comments
    seen.add(el);
    // textContent includes text hidden behind "…see more"; drop the "… more" button label itself
    const copy = el.cloneNode(true);
    copy.querySelector('[data-testid="expandable-text-button"]')?.remove();
    const text = copy.textContent.trim();
    if (!text) continue;
    const pill = document.createElement("span");
    render(pill, { verdict: "pending" });
    el.parentElement.insertBefore(pill, el);
    score(text)
      .then((r) => {
        if (r.verdict === "offline") cache.delete(text); // don't cache failures
        render(pill, r);
      })
      .catch(() => {
        cache.delete(text);
        render(pill, { verdict: "offline", reasons: ["Extension reloaded — refresh the page"] });
      });
  }
}

// Throttle, not debounce: profile pages mutate almost non-stop while loading, so "wait for 300 ms of
// quiet" left new posts (and posts LinkedIn re-rendered, which drops our pills) unlabelled for seconds.
let queued = false;
new MutationObserver(() => {
  if (queued) return;
  queued = true;
  setTimeout(() => {
    queued = false;
    scan();
  }, 300);
}).observe(document.body, { childList: true, subtree: true });
scan();
