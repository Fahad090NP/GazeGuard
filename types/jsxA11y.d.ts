// Type declaration for eslint-plugin-jsx-a11y which ships without types.

declare module "eslint-plugin-jsx-a11y" {
  import type { Linter } from "eslint";

  // Expose only the strict flat config surface used by eslint.config.ts
  const plugin: {
    flatConfigs: {
      strict: Linter.Config;
    };
  };

  export default plugin;
}
