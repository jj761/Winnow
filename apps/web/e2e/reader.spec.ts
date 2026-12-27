/** A reader's path through the app on a phone, against the real stack and fixture feed. */
import { expect, type Page, test } from '@playwright/test';

async function noSideways(page: Page) {
  const fits = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
  expect(fits, 'the page scrolls sideways').toBe(true);
}

async function signUp(page: Page) {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /news picked for you/i })).toBeVisible();
  const agree = page.getByRole('button', { name: 'I agree, continue' });
  await expect(agree).toBeDisabled();
  await page.getByRole('checkbox', { name: /18 or older/i }).check();
  await agree.click();
  await expect(page.getByRole('heading', { name: 'What do you like to read?' })).toBeVisible();
  for (const topic of ['News', 'Sports', 'Food and drink']) {
    await page.getByRole('button', { name: topic, exact: true }).click();
  }
  await page.getByRole('button', { name: 'Show my feed' }).click();
  await expect(page.getByRole('article').nth(9)).toBeVisible();
}

test('a new reader goes from consent to an explained feed', async ({ page }) => {
  await signUp(page);
  await noSideways(page);

  // "Why this?" shows the funnel and this story's path, and closes with Escape.
  await page.getByRole('button', { name: 'Why this?' }).first().click();
  const sheet = page.getByRole('dialog', { name: /why this story/i });
  await expect(sheet.getByText('Shown to you')).toBeVisible();
  await expect(sheet.getByText('Predicted click chance')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(sheet).toBeHidden();

  // "Not interested" hides the card.
  const second = page.getByRole('article').nth(1);
  const hidden = (await second.getByRole('link').first().textContent()) ?? '';
  await second.getByRole('button', { name: 'Not interested' }).click();
  await expect(page.getByText('Hidden. You will see fewer stories like this.')).toBeVisible();
  await expect(page.getByRole('link', { name: hidden, exact: true })).toHaveCount(0);

  // A headline opens a new tab through the click-logging redirect, which sends it on to the
  // stored story URL. (That host lives inside the compose network, so the tab itself ends on
  // an error page; Playwright cannot stub the target of a redirect.)
  const third = page.getByRole('article').nth(2).getByRole('link').first();
  await expect(third).toHaveAttribute('href', /^\/r\/\d+\?req=/);
  const toPublisher = page
    .context()
    .waitForEvent('request', (r) => /^http:\/\/feedsrv:8080\/a\//.test(r.url()));
  const [tab] = await Promise.all([page.waitForEvent('popup'), third.click()]);
  const request = await toPublisher;
  expect(request.redirectedFrom()?.url()).toMatch(/\/r\/\d+\?req=.+&pos=\d+$/);
  await tab.close();

  // The popularity baseline has no explanations.
  await page.getByRole('radio', { name: 'Popular' }).click();
  await expect(page.getByText(/the popularity baseline/i)).toBeVisible();
  await expect(page.getByRole('article').first()).toBeVisible();
  await expect(page.getByRole('button', { name: 'Why this?' })).toHaveCount(0);
});

test('deleting my data signs me out and forgets me', async ({ page }) => {
  await signUp(page);
  await page.getByRole('link', { name: 'Settings' }).click();
  await page.getByRole('button', { name: 'Delete my data' }).click();
  const confirm = page.getByRole('dialog');
  await confirm.getByRole('button', { name: 'Delete everything' }).click();
  await expect(page.getByRole('heading', { name: /news picked for you/i })).toBeVisible();
  expect((await page.request.get('/api/me')).status()).toBe(401);
});

test('results, how it works and privacy read well on a phone', async ({ page }) => {
  await page.goto('/results');
  await expect(page.getByRole('heading', { name: 'Ranking quality' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'New readers' })).toBeVisible();
  await noSideways(page);
  await page.goto('/how-it-works');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
  await noSideways(page);
  await page.goto('/privacy');
  await expect(page.getByText(/consent version/i)).toBeVisible();
  await noSideways(page);
});

test('an unknown address shows the not-found page', async ({ page }) => {
  await page.goto('/no/such/page');
  await expect(page.getByText('Nothing here.')).toBeVisible();
});
