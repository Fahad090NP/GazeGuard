// Extension content script entrypoint.

export default defineContentScript({
  matches: ["*://*.google.com/*"],
  main() {
    console.warn("Hello content.");
  },
});
