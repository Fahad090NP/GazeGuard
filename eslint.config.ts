// Strict ESLint flat configuration for TypeScript, React, HTML, JSON, and YAML.

import js from "@eslint/js";
import json from "@eslint/json";
import eslintComments from "@eslint-community/eslint-plugin-eslint-comments/configs";
import eslintReact from "@eslint-react/eslint-plugin";
import html from "@html-eslint/eslint-plugin";
import * as htmlParser from "@html-eslint/parser";
import { defineConfig, type Config } from "eslint/config";
import eslintConfigPrettier from "eslint-config-prettier/flat";
import { flatConfigs as importFlatConfigs } from "eslint-plugin-import-x";
import jsxA11y from "eslint-plugin-jsx-a11y-x";
import reactHooks from "eslint-plugin-react-hooks";
import { reactRefresh } from "eslint-plugin-react-refresh";
import security from "eslint-plugin-security";
import { configs as sonarjsConfigs } from "eslint-plugin-sonarjs";
import unicorn from "eslint-plugin-unicorn";
import { configs as ymlConfigs } from "eslint-plugin-yml";
import { configs as tsConfigs } from "typescript-eslint";

import { ignoredGlobs } from "./scripts/ignore.ts";

const tsFiles = ["**/*.ts", "**/*.tsx"];

// Strip undefined entries from plugin config maps under noUncheckedIndexedAccess.
function defined(items: (Config | Config[] | undefined)[]): Config[] {
  return items.flat().filter((item): item is Config => item !== undefined);
}

export default defineConfig(
  {
    ignores: ignoredGlobs(),
  },

  // Stale or bogus lint suppressions are reported as errors.

  {
    linterOptions: { reportUnusedDisableDirectives: "error" },
  },
  {
    files: tsFiles,
    extends: defined([
      js.configs.recommended,
      ...tsConfigs.strictTypeChecked,
      ...tsConfigs.stylisticTypeChecked,
      eslintComments.recommended,
      eslintReact.configs["strict-type-checked"],
      reactHooks.configs.flat["recommended-latest"],
      reactRefresh.configs.recommended(),
      jsxA11y.configs.strict,
      importFlatConfigs.recommended,
      importFlatConfigs.typescript,
      unicorn.configs.recommended,
      sonarjsConfigs.recommended,
      security.configs.recommended,
    ]),
    languageOptions: {
      ecmaVersion: 2026,
      sourceType: "module",
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
    settings: {
      react: {
        version: "detect",
      },
      "import-x/resolver": {
        typescript: {
          alwaysTryTypes: true,
        },
      },
    },

    // Strict type-checked, security, complexity, and naming rules
    rules: {
      "@eslint-community/eslint-comments/no-unused-disable": "error",
      "@eslint-community/eslint-comments/require-description": "error",
      "@typescript-eslint/consistent-type-imports": [
        "error",
        { prefer: "type-imports", fixStyle: "inline-type-imports" },
      ],
      "@typescript-eslint/explicit-function-return-type": [
        "error",
        { allowExpressions: true },
      ],
      "@typescript-eslint/explicit-member-accessibility": "error",
      "@typescript-eslint/no-floating-promises": [
        "error",
        { ignoreVoid: false },
      ],
      "@typescript-eslint/no-empty-function": "error",
      "@typescript-eslint/no-explicit-any": "error",
      "@typescript-eslint/no-non-null-assertion": "error",
      "@typescript-eslint/no-shadow": "error",
      "@typescript-eslint/prefer-readonly": "error",
      "@typescript-eslint/restrict-template-expressions": [
        "error",
        { allowNumber: true, allowBoolean: true },
      ],
      "@typescript-eslint/switch-exhaustiveness-check": "error",
      complexity: ["error", 10],
      curly: ["error", "all"],
      eqeqeq: ["error", "always"],

      // Import ordering and dependency boundaries keep modules predictable
      "import-x/first": "error",
      "import-x/newline-after-import": "error",
      "import-x/no-cycle": "error",
      "import-x/no-duplicates": "error",
      "import-x/no-extraneous-dependencies": [
        "error",
        {
          devDependencies: [
            "scripts/**",
            "tests/**",
            "**/*.test.ts",
            "*.config.ts",
          ],
        },
      ],
      "import-x/no-unresolved": ["error", { ignore: ["^/", "^bun:"] }],
      "import-x/order": [
        "error",
        {
          groups: [
            "builtin",
            "external",
            "internal",
            "parent",
            "sibling",
            "index",
          ],
          "newlines-between": "always",
          alphabetize: { order: "asc", caseInsensitive: true },
        },
      ],
      "max-depth": ["error", 3],
      "max-lines": ["error", 800],
      "max-nested-callbacks": ["error", 3],
      "max-params": ["error", 4],
      "no-alert": "error",
      "no-console": ["error", { allow: ["warn", "error"] }],
      "no-eval": "error",
      "no-implied-eval": "error",
      "no-param-reassign": "error",

      // MV3 CSP and Firefox parity forbid unsafe DOM sinks and chrome globals
      "no-restricted-globals": [
        "error",
        {
          name: "chrome",
          message: "Use the browser namespace for Firefox parity",
        },
      ],
      "no-restricted-syntax": [
        "error",
        {
          selector:
            "MemberExpression[property.name='innerHTML'], MemberExpression[computed=true][property.value='innerHTML']",
          message: "innerHTML breaks MV3 CSP and risks script injection",
        },
        {
          selector:
            "MemberExpression[property.name='outerHTML'], MemberExpression[computed=true][property.value='outerHTML']",
          message: "outerHTML breaks MV3 CSP and risks script injection",
        },
        {
          selector:
            "CallExpression[callee.object.name='document'][callee.property.name='write'], CallExpression[callee.object.property.name='document'][callee.property.name='write']",
          message: "document.write is forbidden in extension documents",
        },
      ],
      "no-var": "error",
      "prefer-const": "error",
      "@eslint-react/no-leaked-conditional-rendering": "error",
      "@eslint-react/no-nested-component-definitions": "error",
      "sonarjs/cognitive-complexity": ["error", 15],
      "unicorn/filename-case": [
        "error",
        {
          case: "camelCase",
          ignore: [
            String.raw`^wxt\.config\.ts$`,
            String.raw`^eslint\.config\.ts$`,
            String.raw`^stylelint\.config\.ts$`,
          ],
        },
      ],
      "unicorn/consistent-boolean-name": "off",
      "unicorn/name-replacements": "off",
      "unicorn/no-confusing-array-splice": "off",
      "unicorn/no-top-level-assignment-in-function": "off",
      "unicorn/prefer-await": "off",
      "unicorn/prefer-number-coercion": "off",
    },
  },

  // Node-capable scripts and tests share stricter import and process rules

  {
    files: ["scripts/**/*.ts", "tests/**/*.ts"],

    // CLI scripts and tests exit explicitly, read fixture paths, and invoke git/bun

    rules: {
      "security/detect-non-literal-fs-filename": "off",
      "sonarjs/no-os-command-from-path": "off",
      "unicorn/no-process-exit": "off",
    },
  },

  // CHW conversion indexes bounded RGBA buffers and the fixed 256-entry LUT
  {
    files: ["lib/personDetector.ts"],
    rules: {
      "security/detect-object-injection": "off",
    },
  },
  {
    files: ["entrypoints/**/*.{ts,tsx}", "lib/**/*.{ts,tsx}"],

    // Browser entrypoints and inference modules must never pull in Node builtins

    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: ["node:*"],
              message: "Browser runtime cannot use Node builtins",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["**/*.html"],
    plugins: {
      "@html-eslint": html,
    },
    languageOptions: {
      parser: htmlParser,
    },
    rules: {
      ...html.configs["flat/recommended"].rules,

      // Formatting is owned by bun fmt
      "@html-eslint/attrs-newline": "off",
      "@html-eslint/indent": "off",
      "@html-eslint/lowercase": "error",
      "@html-eslint/no-duplicate-attrs": "error",
      "@html-eslint/no-duplicate-id": "error",
      "@html-eslint/no-extra-spacing-tags": "off",
      "@html-eslint/no-inline-styles": "error",
      "@html-eslint/no-multiple-h1": "error",
      "@html-eslint/no-obsolete-tags": "error",
      "@html-eslint/no-skip-heading-levels": "error",
      "@html-eslint/no-target-blank": "error",
      "@html-eslint/require-button-type": "error",
      "@html-eslint/require-closing-tags": ["error", { selfClosing: "always" }],
      "@html-eslint/require-doctype": "error",
      "@html-eslint/require-img-alt": "error",
      "@html-eslint/require-lang": "error",
      "@html-eslint/require-meta-charset": "error",
      "@html-eslint/require-meta-viewport": "error",
      "@html-eslint/require-title": "error",
    },
  },
  {
    files: ["**/*.json"],
    ignores: ["tsconfig.json"],
    plugins: {
      json,
    },
    language: "json/json",
    rules: {
      ...json.configs.recommended.rules,
      "json/no-duplicate-keys": "error",
      "json/no-empty-keys": "error",
      "json/no-unsafe-values": "error",
    },
  },

  // JSONC files allow comments and trailing commas while strict JSON does not
  {
    files: ["tsconfig.json", "**/*.jsonc", ".vscode/settings.json"],
    plugins: {
      json,
    },
    language: "json/jsonc",
    languageOptions: {
      allowTrailingCommas: true,
    },
    rules: {
      ...json.configs.recommended.rules,
      "json/no-duplicate-keys": "error",
      "json/no-empty-keys": "error",
      "json/no-unsafe-values": "error",
    },
  },

  // YAML configuration and workflow files
  ...ymlConfigs["flat/standard"],
  {
    files: tsFiles,
    extends: [eslintConfigPrettier],
  },
);

// Flat config ends with browser and CLI rule overrides
