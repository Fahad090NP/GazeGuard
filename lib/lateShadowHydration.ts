// Deferred custom-element shadow rescan for asynchronously hydrated pages like YouTube.

export function scheduleLateShadowRescan(rescan: () => void): void {
  globalThis.addEventListener(
    "load",
    () => {
      setTimeout(rescan, 1500); // Allow async Polymer hydration to settle
    },
    { once: true },
  );
}
