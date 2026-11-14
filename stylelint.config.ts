// Strict Stylelint configuration for all repository CSS files.

import type { Config } from "stylelint";

const config: Config = {
  extends: ["stylelint-config-standard"],
  ignoreFiles: ["node_modules/**", ".output/**", ".wxt/**", "tmp/**"],

  // Enforce strict CSS authoring rules without !important or ID selectors
  rules: {
    "alpha-value-notation": "number",
    "color-named": "never",
    "declaration-no-important": true,
    "max-nesting-depth": 3,
    "no-descending-specificity": true,
    "no-duplicate-selectors": true,
    "no-empty-source": true,
    "selector-max-id": 0,
    "selector-max-universal": 1,
    "selector-no-qualifying-type": true,
  },
};

export default config;
