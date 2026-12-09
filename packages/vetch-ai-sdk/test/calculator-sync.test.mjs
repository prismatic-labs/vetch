import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

const CALC_DIR = new URL("../../../docs/calculator/calc/", import.meta.url);
const DIST_DIR = new URL("../dist/", import.meta.url);
const SRC_DIR = new URL("../src/", import.meta.url);

const SOURCEMAP_RE = /\n?\/\/# sourceMappingURL=[^\n]*\n?$/;

const JS_MODULES = ["calculation.js", "node-capability.js"];
const REGISTRY_FILES = [
  "registry/aliases.json",
  "registry/energy.json",
  "registry/pricing.json",
  "registry/wue.json",
  "sensing/global_averages.json",
  "sensing/region_zones.json",
];

function stripSourcemap(text) {
  return text.replace(SOURCEMAP_RE, "").replace(/\n+$/, "") + "\n";
}

describe("docs/calculator/calc matches compiled TypeScript calculator", () => {
  for (const name of JS_MODULES) {
    it(`keeps docs/calculator/calc/${name} in sync with dist/${name}`, () => {
      const expected = stripSourcemap(readFileSync(new URL(name, DIST_DIR), "utf8"));
      const actual = readFileSync(new URL(name, CALC_DIR), "utf8");
      expect(actual).toBe(expected);
    });
  }

  for (const rel of REGISTRY_FILES) {
    it(`keeps docs/calculator/calc/${rel} in sync with src/${rel}`, () => {
      const expected = JSON.parse(readFileSync(new URL(rel, SRC_DIR), "utf8"));
      const actual = JSON.parse(readFileSync(new URL(rel, CALC_DIR), "utf8"));
      expect(actual).toEqual(expected);
    });
  }
});
