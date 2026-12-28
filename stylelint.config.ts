// Strict Stylelint configuration for all repository CSS files.

import type { Config } from "stylelint";

import { ignoredGlobs } from "./scripts/ignore.ts";

const config: Config = {
  extends: ["stylelint-config-standard"],
  ignoreFiles: ignoredGlobs(),

  // Enforce strict CSS authoring rules without !important or ID selectors
  rules: {
    "alpha-value-notation": "number",
    "color-hex-length": "short",
    "color-named": "never",
    "declaration-block-no-duplicate-properties": true,
    "declaration-block-no-redundant-longhand-properties": true,
    "declaration-no-important": true,
    "declaration-property-value-no-unknown": true,
    "custom-property-pattern": "^gg-[a-z][a-z0-9]*(?:-[a-z0-9]+)*$",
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
    "selector-class-pattern": "^(?:root|gg-[a-z][a-z0-9]*(?:-[a-z0-9]+)*)$",
    "shorthand-property-no-redundant-values": true,
    "unit-no-unknown": true,
  },
};

export default config;
