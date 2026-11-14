// Extension background service worker entrypoint.

export default defineBackground(() => {
  console.warn("Hello background!", { id: browser.runtime.id });
});
