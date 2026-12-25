export interface ServiceWorkerRegistrationOptionsLike {
  readonly scope?: string;
  readonly updateViaCache?: 'imports' | 'all' | 'none';
}

export interface ServiceWorkerContainerLike {
  register(scriptURL: string, options?: ServiceWorkerRegistrationOptionsLike): Promise<unknown>;
}

export interface RegisterServiceWorkerOptions {
  readonly isProd?: boolean;
  readonly serviceWorker?: ServiceWorkerContainerLike | undefined;
  readonly scriptUrl?: string;
}

function detectProdMode(): boolean {
  const meta = import.meta as { readonly env?: { readonly PROD?: boolean } };
  return meta.env?.PROD === true;
}

function getBrowserServiceWorker(): ServiceWorkerContainerLike | undefined {
  if (typeof navigator === 'undefined') {
    return undefined;
  }
  return (navigator as unknown as { readonly serviceWorker?: ServiceWorkerContainerLike })
    .serviceWorker;
}

export async function registerServiceWorker(
  options?: RegisterServiceWorkerOptions,
): Promise<boolean> {
  const isProd = options?.isProd ?? detectProdMode();
  if (!isProd) {
    return false;
  }

  const swContainer =
    options && 'serviceWorker' in options ? options.serviceWorker : getBrowserServiceWorker();

  if (!swContainer || typeof swContainer.register !== 'function') {
    return false;
  }

  try {
    await swContainer.register(options?.scriptUrl ?? './sw.js', {
      scope: './',
      updateViaCache: 'none',
    });
    return true;
  } catch {
    return false;
  }
}
