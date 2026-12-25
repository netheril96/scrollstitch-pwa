import {
  OPFS_BG_MEDIAN_FILENAME,
  OPFS_BG_PROBE_FILENAME,
  OPFS_JOB_LOCK_PREFIX,
  OPFS_JOBS_DIR,
  OPFS_STRIP_FILENAME,
  PipelineError,
  getErrorMessage,
  getErrorName,
  type PipelineStage,
} from '../protocol.ts';

export interface SyncAccessHandleLike {
  read(buffer: Uint8Array, options?: { at?: number }): number;
  write(buffer: Uint8Array, options?: { at?: number }): number;
  getSize(): number;
  truncate(newSize: number): void;
  flush(): void;
  close(): void;
}

export interface OpfsFileHandleLike {
  readonly kind: 'file';
  readonly name: string;
  createSyncAccessHandle(): Promise<SyncAccessHandleLike>;
  getFile(): Promise<File>;
}

export interface OpfsDirLike {
  readonly kind: 'directory';
  readonly name: string;
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirLike>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileHandleLike>;
  removeEntry(name: string, options?: { recursive?: boolean }): Promise<void>;
  entries(): AsyncIterableIterator<[string, OpfsDirLike | OpfsFileHandleLike]>;
}

export type OpfsRootLike = OpfsDirLike;

export interface LockManagerLike {
  request<T>(
    name: string,
    options: { mode?: 'exclusive' | 'shared'; ifAvailable?: boolean },
    callback: (lock: unknown | null) => Promise<T> | T,
  ): Promise<T>;
}

export interface OpfsEnvironment {
  readonly getDirectory: () => Promise<OpfsRootLike>;
  readonly locks: LockManagerLike;
  readonly generateJobId?: () => string;
  readonly hasSyncAccessHandleSupport?: () => boolean;
}

export interface AllocatedOutput {
  readonly generation: number;
  readonly filename: string;
  readonly handle: SyncAccessHandleLike;
}

export interface ActiveOutputRecord {
  readonly generation: number;
  readonly filename: string;
}

export interface OpfsByteUsage {
  readonly stripBytes: number;
  readonly outputBytes: number;
}

export interface OrphanGcReport {
  readonly deleted: readonly string[];
  readonly skippedLocked: readonly string[];
  readonly skippedErrors: readonly string[];
}

const CAPABILITY_PROBE_FILENAME = '.cap-check';
const OUTPUT_FILE_PREFIX = 'output-';

function isNotFoundError(err: unknown): boolean {
  return getErrorName(err) === 'NotFoundError';
}

function isNoModificationAllowedError(err: unknown): boolean {
  return getErrorName(err) === 'NoModificationAllowedError';
}

export function mapOpfsError(err: unknown, stage: PipelineStage): PipelineError {
  if (err instanceof PipelineError) {
    return err;
  }
  const name = getErrorName(err);
  if (name === 'QuotaExceededError') {
    return new PipelineError('STORAGE_QUOTA_EXCEEDED', stage, getErrorMessage(err), {
      cause: err,
    });
  }
  if (name === 'SecurityError' || name === 'NotAllowedError') {
    return new PipelineError('STORAGE_UNAVAILABLE', stage, getErrorMessage(err), {
      cause: err,
    });
  }
  return new PipelineError('STORAGE_IO_ERROR', stage, getErrorMessage(err), {
    cause: err,
  });
}

function defaultGenerateJobId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const rand = Math.random().toString(16).slice(2, 10);
  return `job-${Date.now().toString(16)}-${rand}`;
}

interface WorkerNavigatorRuntime {
  readonly storage?: {
    readonly getDirectory?: () => Promise<OpfsRootLike>;
  };
  readonly locks?: LockManagerLike;
}

interface GlobalWithFileHandle {
  readonly navigator?: WorkerNavigatorRuntime;
  readonly FileSystemFileHandle?: {
    readonly prototype?: {
      readonly createSyncAccessHandle?: unknown;
    };
  };
}

export function createBrowserOpfsEnvironment(): OpfsEnvironment {
  const g = globalThis as unknown as GlobalWithFileHandle;
  const storage = g.navigator?.storage;
  const locks = g.navigator?.locks;

  if (!storage || typeof storage.getDirectory !== 'function') {
    throw new PipelineError(
      'UNSUPPORTED_BROWSER',
      'init',
      'Origin Private File System (navigator.storage.getDirectory) is not supported',
    );
  }
  if (!locks || typeof locks.request !== 'function') {
    throw new PipelineError(
      'UNSUPPORTED_BROWSER',
      'init',
      'Web Locks API (navigator.locks) is not supported',
    );
  }
  const fileHandleCtor = g.FileSystemFileHandle;
  const hasSyncHandle =
    typeof fileHandleCtor === 'function' &&
    typeof (fileHandleCtor as { prototype?: { createSyncAccessHandle?: unknown } }).prototype
      ?.createSyncAccessHandle === 'function';
  if (!hasSyncHandle) {
    throw new PipelineError(
      'UNSUPPORTED_BROWSER',
      'init',
      'OPFS FileSystemSyncAccessHandle is not supported in this browser/context',
    );
  }

  return {
    getDirectory: () => storage.getDirectory!(),
    locks,
    hasSyncAccessHandleSupport: () => hasSyncHandle,
  };
}

interface HeldJobLock {
  readonly release: () => void;
  readonly settled: Promise<void>;
}

async function acquireExclusiveJobLock(
  locks: LockManagerLike,
  jobId: string,
): Promise<HeldJobLock> {
  const lockName = `${OPFS_JOB_LOCK_PREFIX}${jobId}`;
  let releaseFn: () => void = () => {};
  let markAcquired: () => void = () => {};
  let markFailed: (err: unknown) => void = () => {};

  const acquiredPromise = new Promise<void>((resolve, reject) => {
    markAcquired = resolve;
    markFailed = reject;
  });

  const lockHeldPromise = new Promise<void>((resolve) => {
    releaseFn = resolve;
  });

  const settled = Promise.resolve()
    .then(() =>
      locks.request(lockName, { mode: 'exclusive' }, async () => {
        markAcquired();
        await lockHeldPromise;
      }),
    )
    .catch((err: unknown) => {
      markFailed(err);
    });

  try {
    await acquiredPromise;
  } catch (err) {
    releaseFn();
    await settled;
    throw mapOpfsError(err, 'init');
  }

  let released = false;
  return {
    release: () => {
      if (!released) {
        released = true;
        releaseFn();
      }
    },
    settled,
  };
}

export class OpfsJobManager {
  private readonly jobId: string;
  private readonly jobsDir: OpfsDirLike;
  private readonly jobDir: OpfsDirLike;
  private readonly locks: LockManagerLike;
  private readonly heldLock: HeldJobLock;
  private readonly lastGcReport: OrphanGcReport;

  private stripHandle: SyncAccessHandleLike | null = null;
  private bgProbeHandle: SyncAccessHandleLike | null = null;
  private bgMedianHandle: SyncAccessHandleLike | null = null;
  private readonly openOutputs = new Map<string, SyncAccessHandleLike>();
  private nextGeneration = 1;
  private activeOutput: ActiveOutputRecord | null = null;
  private disposed = false;

  private constructor(
    jobId: string,
    jobsDir: OpfsDirLike,
    jobDir: OpfsDirLike,
    locks: LockManagerLike,
    heldLock: HeldJobLock,
    lastGcReport: OrphanGcReport,
  ) {
    this.jobId = jobId;
    this.jobsDir = jobsDir;
    this.jobDir = jobDir;
    this.locks = locks;
    this.heldLock = heldLock;
    this.lastGcReport = lastGcReport;
  }

  static async create(env: OpfsEnvironment): Promise<OpfsJobManager> {
    if (
      !env ||
      typeof env.getDirectory !== 'function' ||
      !env.locks ||
      typeof env.locks.request !== 'function'
    ) {
      throw new PipelineError(
        'UNSUPPORTED_BROWSER',
        'init',
        'OPFS storage and Web Locks APIs are required',
      );
    }
    if (env.hasSyncAccessHandleSupport && !env.hasSyncAccessHandleSupport()) {
      throw new PipelineError(
        'UNSUPPORTED_BROWSER',
        'init',
        'OPFS FileSystemSyncAccessHandle is not supported',
      );
    }

    let root: OpfsRootLike;
    try {
      root = await env.getDirectory();
    } catch (err) {
      throw mapOpfsError(err, 'init');
    }

    const jobId = (env.generateJobId ?? defaultGenerateJobId)();
    const heldLock = await acquireExclusiveJobLock(env.locks, jobId);

    let jobsDir: OpfsDirLike | null = null;
    let createdJobDir = false;
    try {
      jobsDir = await root.getDirectoryHandle(OPFS_JOBS_DIR, { create: true });
      const jobDir = await jobsDir.getDirectoryHandle(jobId, { create: true });
      createdJobDir = true;

      // Probe runtime createSyncAccessHandle support (catches Safari Private Browsing SecurityError/NotAllowedError).
      const probeFile = await jobDir.getFileHandle(CAPABILITY_PROBE_FILENAME, { create: true });
      if (typeof probeFile.createSyncAccessHandle !== 'function') {
        throw new PipelineError(
          'UNSUPPORTED_BROWSER',
          'init',
          'OPFS FileSystemSyncAccessHandle is not available on file handles',
        );
      }
      const probeSync = await probeFile.createSyncAccessHandle();
      try {
        probeSync.flush();
      } finally {
        probeSync.close();
      }
      await jobDir.removeEntry(CAPABILITY_PROBE_FILENAME).catch(() => {});

      const gcReport = await OpfsJobManager.gcOrphanJobsInternal(jobsDir, env.locks, jobId);
      return new OpfsJobManager(jobId, jobsDir, jobDir, env.locks, heldLock, gcReport);
    } catch (err) {
      if (jobsDir && createdJobDir) {
        await jobsDir.removeEntry(jobId, { recursive: true }).catch(() => {});
      }
      heldLock.release();
      await heldLock.settled;
      throw mapOpfsError(err, 'init');
    }
  }

  private static async gcOrphanJobsInternal(
    jobsDir: OpfsDirLike,
    locks: LockManagerLike,
    activeJobId: string,
  ): Promise<OrphanGcReport> {
    const deleted: string[] = [];
    const skippedLocked: string[] = [];
    const skippedErrors: string[] = [];

    const candidateNames: string[] = [];
    try {
      for await (const [name] of jobsDir.entries()) {
        if (name !== activeJobId) {
          candidateNames.push(name);
        }
      }
    } catch {
      return { deleted, skippedLocked, skippedErrors };
    }

    for (const name of candidateNames) {
      const lockName = `${OPFS_JOB_LOCK_PREFIX}${name}`;
      try {
        await locks.request(
          lockName,
          { mode: 'exclusive', ifAvailable: true },
          async (lock) => {
            if (lock === null) {
              skippedLocked.push(name);
              return;
            }
            try {
              await jobsDir.removeEntry(name, { recursive: true });
              deleted.push(name);
            } catch (err) {
              if (isNotFoundError(err)) {
                return;
              }
              if (isNoModificationAllowedError(err)) {
                skippedErrors.push(name);
                return;
              }
              skippedErrors.push(name);
            }
          },
        );
      } catch {
        skippedErrors.push(name);
      }
    }

    return { deleted, skippedLocked, skippedErrors };
  }

  getJobId(): string {
    return this.jobId;
  }

  getJobDirPath(): string {
    return `${OPFS_JOBS_DIR}/${this.jobId}`;
  }

  getActiveOutput(): ActiveOutputRecord | null {
    return this.activeOutput;
  }

  getStartupGcReport(): OrphanGcReport {
    return this.lastGcReport;
  }

  async gcOrphanJobs(): Promise<OrphanGcReport> {
    this.assertNotDisposed('init');
    return OpfsJobManager.gcOrphanJobsInternal(this.jobsDir, this.locks, this.jobId);
  }

  async openStripHandle(options?: { create?: boolean }): Promise<SyncAccessHandleLike> {
    this.assertNotDisposed('stitch');
    if (this.stripHandle !== null) {
      throw new PipelineError(
        'STORAGE_IO_ERROR',
        'stitch',
        'strips.rgb SyncAccessHandle is already open',
      );
    }

    const shouldCreate = options?.create ?? false;
    const syncHandle = await this.openAuxiliaryHandle(OPFS_STRIP_FILENAME, shouldCreate, 'stitch');
    this.stripHandle = syncHandle;
    return syncHandle;
  }

  closeStripHandle(): void {
    if (this.stripHandle !== null) {
      const handle = this.stripHandle;
      this.stripHandle = null;
      handle.close();
    }
  }

  async openBgProbeHandle(): Promise<SyncAccessHandleLike> {
    this.assertNotDisposed('stitch');
    if (this.bgProbeHandle !== null) {
      throw new PipelineError(
        'STORAGE_IO_ERROR',
        'stitch',
        `${OPFS_BG_PROBE_FILENAME} SyncAccessHandle is already open`,
      );
    }

    const syncHandle = await this.openAuxiliaryHandle(OPFS_BG_PROBE_FILENAME, true, 'stitch');
    this.bgProbeHandle = syncHandle;
    return syncHandle;
  }

  async closeAndDeleteBgProbe(stage: PipelineStage = 'stitch'): Promise<void> {
    if (this.bgProbeHandle !== null) {
      const handle = this.bgProbeHandle;
      this.bgProbeHandle = null;
      try {
        handle.close();
      } catch {
        // Proceed with best-effort file removal even if close() throws.
      }
    }
    if (!this.disposed) {
      await this.safeRemoveFile(OPFS_BG_PROBE_FILENAME, stage);
    }
  }

  async openBgMedianHandle(options?: { create?: boolean }): Promise<SyncAccessHandleLike> {
    this.assertNotDisposed('stitch');
    if (this.bgMedianHandle !== null) {
      throw new PipelineError(
        'STORAGE_IO_ERROR',
        'stitch',
        `${OPFS_BG_MEDIAN_FILENAME} SyncAccessHandle is already open`,
      );
    }

    const shouldCreate = options?.create ?? false;
    const syncHandle = await this.openAuxiliaryHandle(
      OPFS_BG_MEDIAN_FILENAME,
      shouldCreate,
      'stitch',
    );
    this.bgMedianHandle = syncHandle;
    return syncHandle;
  }

  closeBgMedianHandle(): void {
    if (this.bgMedianHandle !== null) {
      const handle = this.bgMedianHandle;
      this.bgMedianHandle = null;
      handle.close();
    }
  }

  async closeAndDeleteBgMedian(stage: PipelineStage = 'stitch'): Promise<void> {
    if (this.bgMedianHandle !== null) {
      const handle = this.bgMedianHandle;
      this.bgMedianHandle = null;
      try {
        handle.close();
      } catch {
        // Proceed with best-effort file removal even if close() throws.
      }
    }
    if (!this.disposed) {
      await this.safeRemoveFile(OPFS_BG_MEDIAN_FILENAME, stage);
    }
  }

  async withStripHandle<T>(
    options: { create?: boolean },
    fn: (handle: SyncAccessHandleLike) => Promise<T> | T,
  ): Promise<T> {
    const handle = await this.openStripHandle(options);
    try {
      return await fn(handle);
    } finally {
      this.closeStripHandle();
    }
  }

  async allocateOutputGeneration(ext: 'png' | 'jpg'): Promise<AllocatedOutput> {
    this.assertNotDisposed('encode');
    const generation = this.nextGeneration;
    this.nextGeneration += 1;
    const filename = `${OUTPUT_FILE_PREFIX}${generation}.${ext}`;

    let createdFile = false;
    try {
      const fileHandle = await this.jobDir.getFileHandle(filename, { create: true });
      createdFile = true;
      const handle = await fileHandle.createSyncAccessHandle();
      this.openOutputs.set(filename, handle);
      return { generation, filename, handle };
    } catch (err) {
      if (createdFile) {
        await this.jobDir.removeEntry(filename).catch(() => {});
      }
      throw mapOpfsError(err, 'encode');
    }
  }

  closeOutputHandle(filename: string): void {
    const handle = this.openOutputs.get(filename);
    if (handle !== undefined) {
      this.openOutputs.delete(filename);
      handle.close();
    }
  }

  async commitOutputGeneration(generation: number, filename: string): Promise<void> {
    this.assertNotDisposed('encode');
    if (this.openOutputs.has(filename)) {
      throw new PipelineError(
        'STORAGE_IO_ERROR',
        'encode',
        `Cannot commit output generation '${filename}' while its SyncAccessHandle is still open`,
      );
    }

    const previous = this.activeOutput;
    this.activeOutput = { generation, filename };

    // Best-effort removal of superseded generation(s); a locked old file must never roll back
    // or fail the newly committed active output.
    const staleOutputs = new Set<string>();
    if (previous !== null && previous.filename !== filename) {
      staleOutputs.add(previous.filename);
    }
    try {
      for await (const [entryName] of this.jobDir.entries()) {
        if (entryName.startsWith(OUTPUT_FILE_PREFIX) && entryName !== filename) {
          staleOutputs.add(entryName);
        }
      }
    } catch {
      // Directory scan is advisory; still attempt removing the known previous generation below.
    }

    for (const stale of staleOutputs) {
      await this.safeRemoveFile(stale, 'encode').catch(() => {});
    }
  }

  async discardOutputGeneration(filename: string): Promise<void> {
    const open = this.openOutputs.get(filename);
    if (open !== undefined) {
      this.openOutputs.delete(filename);
      try {
        open.close();
      } catch {
        // Proceed with best-effort file removal even if close() throws.
      }
    }
    if (this.activeOutput?.filename === filename) {
      this.activeOutput = null;
    }
    await this.safeRemoveFile(filename, 'encode');
  }

  async purgeJobFiles(): Promise<void> {
    this.safeCloseAllHandles();
    this.activeOutput = null;

    if (this.disposed) {
      return;
    }

    const names = new Set<string>([OPFS_BG_PROBE_FILENAME, OPFS_BG_MEDIAN_FILENAME]);
    try {
      for await (const [entryName] of this.jobDir.entries()) {
        names.add(entryName);
      }
    } catch (err) {
      throw mapOpfsError(err, 'stitch');
    }

    for (const name of names) {
      await this.safeRemoveFile(name, 'stitch');
    }
  }

  async measureStripAndOutputBytes(stage: PipelineStage = 'encode'): Promise<OpfsByteUsage> {
    if (this.disposed) {
      return { stripBytes: 0, outputBytes: 0 };
    }

    let stripBytes = 0;
    if (this.stripHandle !== null) {
      stripBytes = this.stripHandle.getSize();
    } else {
      stripBytes = await this.measureFileSize(OPFS_STRIP_FILENAME, stage);
    }

    let outputBytes = 0;
    if (this.activeOutput !== null) {
      const openHandle = this.openOutputs.get(this.activeOutput.filename);
      if (openHandle !== undefined) {
        outputBytes = openHandle.getSize();
      } else {
        outputBytes = await this.measureFileSize(this.activeOutput.filename, stage);
      }
    }

    return { stripBytes, outputBytes };
  }

  async dispose(): Promise<void> {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    try {
      this.safeCloseAllHandles();
      this.activeOutput = null;
      await this.jobsDir.removeEntry(this.jobId, { recursive: true }).catch(() => {});
    } finally {
      this.heldLock.release();
      await this.heldLock.settled;
    }
  }

  private async openAuxiliaryHandle(
    filename: string,
    shouldCreate: boolean,
    stage: PipelineStage,
  ): Promise<SyncAccessHandleLike> {
    let existedBefore = false;
    if (shouldCreate) {
      try {
        await this.jobDir.getFileHandle(filename, { create: false });
        existedBefore = true;
      } catch {
        existedBefore = false;
      }
    }

    let createdNewFile = false;
    try {
      const fileHandle = await this.jobDir.getFileHandle(filename, {
        create: shouldCreate,
      });
      createdNewFile = shouldCreate && !existedBefore;
      return await fileHandle.createSyncAccessHandle();
    } catch (err) {
      if (createdNewFile) {
        await this.jobDir.removeEntry(filename).catch(() => {});
      }
      throw mapOpfsError(err, stage);
    }
  }

  private safeCloseAllHandles(): void {
    if (this.stripHandle !== null) {
      const strip = this.stripHandle;
      this.stripHandle = null;
      try {
        strip.close();
      } catch {
        // Isolate handle close failures so remaining handles and lock release always run.
      }
    }
    if (this.bgProbeHandle !== null) {
      const bgProbe = this.bgProbeHandle;
      this.bgProbeHandle = null;
      try {
        bgProbe.close();
      } catch {
        // Isolate handle close failures so remaining handles and lock release always run.
      }
    }
    if (this.bgMedianHandle !== null) {
      const bgMedian = this.bgMedianHandle;
      this.bgMedianHandle = null;
      try {
        bgMedian.close();
      } catch {
        // Isolate handle close failures so remaining handles and lock release always run.
      }
    }
    for (const [filename, handle] of this.openOutputs.entries()) {
      this.openOutputs.delete(filename);
      try {
        handle.close();
      } catch {
        // Isolate handle close failures so remaining handles and lock release always run.
      }
    }
  }

  private async measureFileSize(filename: string, stage: PipelineStage): Promise<number> {
    try {
      const fh = await this.jobDir.getFileHandle(filename, { create: false });
      const file = await fh.getFile();
      return file.size;
    } catch (err) {
      if (isNotFoundError(err)) {
        return 0;
      }
      throw mapOpfsError(err, stage);
    }
  }

  private async safeRemoveFile(filename: string, stage: PipelineStage): Promise<void> {
    try {
      await this.jobDir.removeEntry(filename, { recursive: false });
    } catch (err) {
      if (isNotFoundError(err)) {
        return;
      }
      throw mapOpfsError(err, stage);
    }
  }

  private assertNotDisposed(stage: PipelineStage): void {
    if (this.disposed) {
      throw new PipelineError('STORAGE_UNAVAILABLE', stage, 'OPFS job manager has been disposed');
    }
  }
}
