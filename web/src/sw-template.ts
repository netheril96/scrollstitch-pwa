declare const __SCROLLSTITCH_CACHE_PREFIX__: string;
declare const __SCROLLSTITCH_CACHE_NAME__: string;
declare const __SCROLLSTITCH_PRECACHE_URLS__: readonly string[];

(() => {
  const sw = self as unknown as ServiceWorkerGlobalScope;
  const CACHE_PREFIX: string = __SCROLLSTITCH_CACHE_PREFIX__;
  const CACHE_NAME: string = __SCROLLSTITCH_CACHE_NAME__;
  const PRECACHE_URLS: readonly string[] = __SCROLLSTITCH_PRECACHE_URLS__;

  sw.addEventListener('install', (event: ExtendableEvent) => {
    event.waitUntil(
      (async () => {
        const cache = await caches.open(CACHE_NAME);
        const requests = PRECACHE_URLS.map(
          (relUrl) => new Request(new URL(relUrl, sw.location.href).href, { cache: 'reload' }),
        );
        await cache.addAll(requests);
        await sw.skipWaiting();
      })(),
    );
  });

  sw.addEventListener('activate', (event: ExtendableEvent) => {
    event.waitUntil(
      (async () => {
        const keys = await caches.keys();
        await Promise.all(
          keys
            .filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
            .map((key) => caches.delete(key)),
        );
        await sw.clients.claim();
      })(),
    );
  });

  sw.addEventListener('fetch', (event: FetchEvent) => {
    const request = event.request;
    if (request.method !== 'GET') {
      return;
    }

    const url = new URL(request.url);
    if (url.origin !== sw.location.origin) {
      return;
    }

    event.respondWith(
      (async () => {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(request, {
          ignoreSearch: request.mode === 'navigate',
        });
        if (cached) {
          return cached;
        }

        if (request.mode === 'navigate') {
          const indexUrl = new URL('./index.html', sw.location.href).href;
          const rootUrl = new URL('./', sw.location.href).href;
          const fallback = (await cache.match(indexUrl)) ?? (await cache.match(rootUrl));
          if (fallback) {
            return fallback;
          }
        }

        return fetch(request);
      })(),
    );
  });
})();
