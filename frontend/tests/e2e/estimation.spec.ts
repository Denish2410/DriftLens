import { expect, test } from "@playwright/test";

// Label-free estimation through the UI, checked at desktop, tablet and phone widths.
test("calibrate, estimate and inspect an ESTIMATED accuracy", async ({ page }) => {
  const email = `est${Date.now()}@example.com`;
  await page.goto("/register");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill("E2e-Password-123");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page).toHaveURL(/\/projects/);
  await page.getByLabel("Name").first().fill("estimation");
  await page.getByRole("button", { name: "Create" }).click();
  await page.getByRole("link", { name: "estimation" }).click();

  await page.getByRole("link", { name: "Dataset studio" }).click();
  await page.getByRole("button", { name: "Generate" }).click();
  await expect(page.getByText(/demo-customer_churn-seed0 v1/)).toBeVisible();
  await page.getByLabel("Seed").fill("7");
  await page.getByRole("button", { name: "Generate" }).click();
  await expect(page.getByText(/demo-customer_churn-seed7 v1/)).toBeVisible();

  await page.getByRole("link", { name: "Model registry" }).click();
  await page.getByLabel("Name").fill("churn");
  await page.getByRole("button", { name: "Register" }).click();
  await page.getByRole("link", { name: "Retraining" }).click();
  await page.getByLabel("Model").selectOption({ label: "churn (Binary classification)" });
  const training = page.getByLabel("Training dataset");
  const seed0 = await training.locator("option", { hasText: "seed0" }).getAttribute("value");
  await training.selectOption(seed0!);
  for (const f of ["tenure_months", "monthly_charges", "support_tickets", "usage_hours"]) {
    await page.getByRole("checkbox", { name: f, exact: true }).check();
  }
  await page.getByRole("button", { name: "Train candidate" }).click();
  await expect(page.getByText("completed")).toBeVisible({ timeout: 60_000 });

  await page.getByRole("link", { name: "Estimated performance" }).click();
  await page.getByLabel("Model version (binary classifiers)").selectOption({ index: 1 });
  await expect(page.getByText("No calibration profile yet")).toBeVisible();
  const ref = page.getByLabel("Labelled reference dataset");
  // the training dataset: the backend must restrict itself to the held-out split
  await ref.selectOption((await ref.locator("option", { hasText: "seed0" }).getAttribute("value"))!);
  await page.getByRole("button", { name: "Fit calibration profile" }).click();
  await expect(page.getByText(/Training holdout split/)).toBeVisible();

  const prod = page.getByRole("combobox", { name: "Dataset", exact: true });
  await prod.selectOption((await prod.locator("option", { hasText: "seed7" }).getAttribute("value"))!);
  await page.getByRole("button", { name: "Estimate accuracy" }).click();
  await expect(page.getByLabel(/Estimated accuracy \d/)).toBeVisible();
  await expect(page.getByText("ESTIMATED").first()).toBeVisible();
  await expect(page.getByText("MEASURED").first()).toBeVisible();
  await expect(page.getByRole("note").first()).toContainText("Not reportable");

  for (const [name, width, height] of [["desktop", 1280, 900], ["tablet", 820, 1180], ["mobile", 390, 844]] as const) {
    await page.setViewportSize({ width, height });
    await expect(page.getByLabel(/Estimated accuracy \d/)).toBeVisible();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow, `${name} has no horizontal page overflow`).toBeLessThanOrEqual(1);
    await page.screenshot({ path: `test-results/estimation-${name}.png`, fullPage: true });
  }
});
