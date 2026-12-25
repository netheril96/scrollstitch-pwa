import {
  OPFS_JOBS_DIR,
  PipelineError,
  getErrorMessage,
  getErrorName,
  type OutputMimeType,
} from '../protocol.ts';

export interface OpfsFileHandleReadLike {
  getFile(): Promise<File>;
}

export interface OpfsDirReadLike {
  getDirectoryHandle(name: string, options?: { readonly create?: boolean }): Promise<OpfsDirReadLike>;
  getFileHandle(name: string, options?: { readonly create?: boolean }): Promise<OpfsFileHandleReadLike>;
}

export interface ShareNavigatorLike {
  canShare?(data?: { readonly files?: File[]; readonly title?: string }): boolean;
  share?(data?: { readonly files?: File[]; readonly title?: string }): Promise<void>;
}

export interface DownloadAnchorLike {
  href: string;
  download: string;
  rel?: string;
  click(): void;
  remove(): void;
}

export interface DownloadDocumentLike {
  createElement(tag: 'a'): DownloadAnchorLike;
  readonly body: {
    appendChild(node: DownloadAnchorLike): unknown;
  } | null;
}

export interface UrlApiLike {
  createObjectURL(blob: Blob): string;
  revokeObjectURL(url: string): void;
}

export interface ShareEnvironment {
  readonly navigator?: ShareNavigatorLike | undefined;
  readonly document?: DownloadDocumentLike | undefined;
  readonly urlApi?: UrlApiLike | undefined;
  readonly scheduleRevoke?: (fn: () => void) => void;
}

export type ShareOutcome =
  | { readonly outcome: 'shared' }
  | { readonly outcome: 'cancelled' }
  | { readonly outcome: 'downloaded' };

interface BrowserGlobalsLike {
  readonly navigator?: ShareNavigatorLike & {
    readonly storage?: {
      getDirectory?(): Promise<OpfsDirReadLike>;
    };
  };
  readonly document?: DownloadDocumentLike;
  readonly URL?: UrlApiLike;
}

function defaultScheduleRevoke(fn: () => void): void {
  // Keep blob URL alive long enough for iOS Safari's native "Do you want to download...?" modal.
  setTimeout(fn, 60_000);
}

function getDefaultShareEnvironment(): ShareEnvironment {
  const g = globalThis as unknown as BrowserGlobalsLike;
  return {
    navigator: g.navigator,
    document: g.document,
    urlApi: g.URL,
    scheduleRevoke: defaultScheduleRevoke,
  };
}

/**
 * Opens `jobs/<jobId>/<opfsFilename>` in OPFS (after the worker closed its SyncAccessHandle)
 * and wraps the resulting OPFS `File` zero-copy with an explicit MIME type and suggested filename
 * so iOS Safari `navigator.canShare({ files })` and "Save Image" work reliably.
 */
export async function loadOutputFileFromOpfs(
  jobId: string,
  opfsFilename: string,
  suggestedName: string,
  mimeType: OutputMimeType,
  storageRoot?: OpfsDirReadLike,
): Promise<File> {
  let root = storageRoot;
  if (!root) {
    const g = globalThis as unknown as BrowserGlobalsLike;
    const getDir = g.navigator?.storage?.getDirectory;
    if (typeof getDir !== 'function') {
      throw new PipelineError(
        'STORAGE_UNAVAILABLE',
        'encode',
        'OPFS navigator.storage.getDirectory is unavailable on the main thread',
      );
    }
    try {
      root = await getDir.call(g.navigator!.storage);
    } catch (err) {
      throw new PipelineError('STORAGE_UNAVAILABLE', 'encode', getErrorMessage(err), {
        cause: err,
      });
    }
  }

  try {
    const jobsDir = await root.getDirectoryHandle(OPFS_JOBS_DIR, { create: false });
    const jobDir = await jobsDir.getDirectoryHandle(jobId, { create: false });
    const fileHandle = await jobDir.getFileHandle(opfsFilename, { create: false });
    const opfsFile = await fileHandle.getFile();
    return new File([opfsFile], suggestedName, {
      type: mimeType,
      lastModified: opfsFile.lastModified || Date.now(),
    });
  } catch (err) {
    const name = getErrorName(err);
    if (name === 'SecurityError' || name === 'NotAllowedError') {
      throw new PipelineError('STORAGE_UNAVAILABLE', 'encode', getErrorMessage(err), {
        cause: err,
      });
    }
    throw new PipelineError('STORAGE_IO_ERROR', 'encode', getErrorMessage(err), {
      cause: err,
    });
  }
}

/**
 * Triggers a direct `<a download>` for a `File` or `Blob`, revoking the Object URL cleanly.
 */
export function triggerFileDownload(
  blob: Blob,
  filename: string,
  env: ShareEnvironment = getDefaultShareEnvironment(),
): void {
  const doc = env.document;
  const urlApi = env.urlApi;
  if (!doc || !urlApi) {
    throw new Error('Download requires browser document and URL APIs');
  }

  const objectUrl = urlApi.createObjectURL(blob);
  const anchor = doc.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = 'noopener';

  if (doc.body) {
    doc.body.appendChild(anchor);
  }
  try {
    anchor.click();
  } finally {
    anchor.remove();
    const revoke = (): void => {
      urlApi.revokeObjectURL(objectUrl);
    };
    if (env.scheduleRevoke) {
      env.scheduleRevoke(revoke);
    } else {
      revoke();
    }
  }
}

/**
 * Invokes Web Share API Level 2 (`navigator.share({ files: [file] })`) synchronously when
 * supported, falling back cleanly to `<a download>` when `canShare` is unavailable or false.
 *
 * Must be called directly inside a user tap/click handler so iOS Safari's transient activation
 * requirement is satisfied.
 */
export async function shareOrDownloadFile(
  file: File,
  env: ShareEnvironment = getDefaultShareEnvironment(),
): Promise<ShareOutcome> {
  const nav = env.navigator;
  const sharePayload = { files: [file], title: file.name };

  if (nav && typeof nav.share === 'function' && typeof nav.canShare === 'function') {
    let canShareFiles = false;
    try {
      canShareFiles = nav.canShare(sharePayload);
    } catch {
      canShareFiles = false;
    }

    if (canShareFiles) {
      try {
        await nav.share(sharePayload);
        return { outcome: 'shared' };
      } catch (err) {
        if (getErrorName(err) === 'AbortError') {
          return { outcome: 'cancelled' };
        }
        throw err;
      }
    }
  }

  triggerFileDownload(file, file.name, env);
  return { outcome: 'downloaded' };
}

export function downloadTextFile(
  filename: string,
  text: string,
  mimeType = 'application/json',
  env: ShareEnvironment = getDefaultShareEnvironment(),
): void {
  const blob = new Blob([text], { type: mimeType });
  triggerFileDownload(blob, filename, env);
}
