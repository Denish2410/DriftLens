import { defineConfig } from "@playwright/test";

// Runs against a live stack (docker compose up) - see docs/TESTING.md.
export default defineConfig({
  testDir: "tests/e2e",
  timeout: 120_000,
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:5173",
    trace: "retain-on-failure",
    // Use a locally installed Chrome when Playwright's bundled browser is unavailable.
    launchOptions: process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {},
  },
});
