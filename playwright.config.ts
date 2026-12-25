import { defineConfig } from '@playwright/test';

const inContainer = process.env.SCROLLSTITCH_IN_CONTAINER === '1';

export default defineConfig({
  testDir: './tests/e2e',
  testMatch: '**/*.spec.ts',
  timeout: 60_000,
  expect: {
    timeout: 15_000,
  },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [['list']],
  use: {
    acceptDownloads: true,
    trace: 'off',
  },
  projects: [
    {
      name: 'chromium',
      grep: /Chromium/,
      use: {
        browserName: 'chromium',
        launchOptions: inContainer
          ? {
              chromiumSandbox: false,
              args: ['--no-sandbox'],
            }
          : {},
      },
    },
    {
      name: 'webkit',
      grep: /WebKit/,
      use: {
        browserName: 'webkit',
      },
    },
  ],
});
