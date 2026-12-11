// All network calls live here: content scripts on linkedin.com cannot reach localhost
// (CORS + Private Network Access); host_permissions exempts the service worker.
const API = "http://127.0.0.1:8000/score";

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type !== "score") return false;
  fetch(API, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: msg.text }),
  })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then(sendResponse)
    .catch(() => sendResponse({ verdict: "offline", reasons: ["Start the server: python -m ratai.server"] }));
  return true; // keep the message channel open for the async reply
});
