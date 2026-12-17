import { expect, test } from '@playwright/test';

test('every tab works and the models produce output, without page errors', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => m.type() === 'error' && errors.push(`console: ${m.text()}`));

  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Does Synthetic Data Help?' })).toBeVisible();
  await expect(page.getByText('Honest finding')).toBeVisible();

  // Generate: 16 images from the final BreastMNIST generator
  await page.getByRole('button', { name: 'Generate', exact: true }).click();
  await expect(page.getByTestId('generated').getByRole('img')).toHaveCount(16, { timeout: 60_000 });

  // Spot the Fake: one round, one answer, score moves to x / 1
  await page.getByRole('tab', { name: 'Spot the Fake' }).click();
  await page.getByRole('button', { name: 'Start' }).click();
  await expect(page.getByRole('img', { name: 'Left image' })).toBeVisible({ timeout: 60_000 });
  await page.getByRole('button', { name: 'Left is real' }).click();
  await expect(page.getByTestId('score')).toContainText('/ 1');
  await expect(page.getByTestId('feedback')).toContainText(/Correct|Fooled/);

  // Classify: a real test image through both models
  await page.getByRole('tab', { name: 'Classify' }).click();
  await page.getByRole('button', { name: /^Test image 1,/ }).click();
  await expect(page.getByTestId('truth')).toContainText('Ground truth');
  await page.getByRole('button', { name: 'Classify with both models' }).click();
  const predictions = page.getByTestId('predictions');
  await expect(predictions).toContainText('Model A', { timeout: 60_000 });
  await expect(predictions).toContainText('Model B');
  await expect(predictions.getByText(/^\d+\.\d%$/)).toHaveCount(4);

  // Results and How it works
  await page.getByRole('tab', { name: 'Results' }).click();
  await expect(page.getByTestId('results-table')).toContainText('GAN class balancing');
  await expect(page.getByRole('img', { name: /Macro F1 and AUC vs amount/ })).toBeVisible();
  await page.getByRole('tab', { name: 'How it works' }).click();
  await expect(page.getByRole('list', { name: 'Pipeline' }).getByRole('listitem')).toHaveCount(6);

  // Second dataset: generate again
  await page.getByLabel('Dataset').selectOption('pneumoniamnist');
  await page.getByRole('tab', { name: 'Generate' }).click();
  await page.getByLabel('Class', { exact: true }).selectOption({ label: 'pneumonia' });
  await page.getByRole('button', { name: 'Generate', exact: true }).click();
  await expect(page.getByTestId('generated').getByRole('img')).toHaveCount(16, { timeout: 60_000 });

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow, 'no horizontal scrolling').toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test('theme toggle switches to dark mode', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(page.locator('html')).toHaveClass(/dark/);
});
