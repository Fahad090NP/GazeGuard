// Strict Stylelint configuration for all repository CSS files.

import type { Config } from "stylelint";

const config: Config = {
  extends: ["stylelint-config-standard"],
  ignoreFiles: ["node_modules/**", ".output/**", ".wxt/**", "tmp/**"],

  // Enforce strict CSS authoring rules without !important or ID selectors
  rules: {
    "alpha-value-notation": "number",
    "color-hex-length": "short",
    "color-named": "never",
    "declaration-block-no-duplicate-properties": true,
    "declaration-block-no-redundant-longhand-properties": true,
    "declaration-no-important": true,
    "font-family-no-duplicate-names": true,
    "function-no-unknown": true,
    "max-nesting-depth": 3,
    "no-descending-specificity": true,
    "no-duplicate-selectors": true,
    "no-empty-source": true,
    "property-no-unknown": true,
    "selector-max-class": 3,
    "selector-max-id": 0,
    "selector-max-type": 2,
    "selector-max-universal": 1,
    "selector-no-qualifying-type": true,
    "shorthand-property-no-redundant-values": true,
    "unit-no-unknown": true,
  },
};

export default config;
