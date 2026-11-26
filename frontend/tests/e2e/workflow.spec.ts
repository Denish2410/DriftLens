import { expect, test } from "@playwright/test";

// Full reliability workflow against a running stack (docker compose up).
test("register → demo data → train → stress test → vulnerability map → report", async ({ page }) => {
  const email = `e2e${Date.now()}@example.com`;
  await page.goto("/register");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill("E2e-Password-123");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page).toHaveURL(/\/projects/);

  await page.getByLabel("Name").first().fill("e2e-project");
  await page.getByRole("button", { name: "Create" }).click();
  await page.getByRole("link", { name: "e2e-project" }).click();

  await page.getByRole("link", { name: "Dataset studio" }).click();
  await page.getByRole("button", { name: "Generate" }).click();
  await expect(page.getByText(/demo-customer_churn-seed0 v1/)).toBeVisible();

  await page.getByRole("link", { name: "Model registry" }).click();
  await page.getByLabel("Name").fill("churn");
  await page.getByRole("button", { name: "Register" }).click();

  await page.getByRole("link", { name: "Retraining" }).click();
  await page.getByLabel("Model").selectOption({ label: "churn (Binary classification)" });
  await page.getByLabel("Training dataset").selectOption({ index: 1 });
  for (const f of ["tenure_months", "monthly_charges", "support_tickets", "usage_hours"]) {
    await page.getByRole("checkbox", { name: f, exact: true }).check();
  }
  await page.getByRole("button", { name: "Train candidate" }).click();
  await expect(page.getByText("completed")).toBeVisible({ timeout: 60_000 });

  await page.getByRole("link", { name: "Stress testing" }).click();
  await page.getByLabel(/Model version/).selectOption({ index: 1 });
  await page.getByLabel(/Evaluation dataset/).selectOption({ index: 1 });
  await page.getByRole("checkbox", { name: "tenure_months", exact: true }).check();
  await page.getByRole("button", { name: "Run stress test" }).click();
  await expect(page.getByText(/Robustness curves/)).toBeVisible({ timeout: 90_000 });

  await page.getByRole("link", { name: "Vulnerabilities" }).click();
  await expect(page.getByText(/Scenario ranking/)).toBeVisible();

  await page.getByRole("link", { name: "Reports" }).click();
  await page.getByLabel("Type").selectOption("incident_history");
  await page.getByRole("button", { name: "Generate report" }).click();
  await expect(page.getByText("Incident history report")).toBeVisible();
});
