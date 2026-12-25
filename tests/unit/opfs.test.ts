import { describe, expect, it } from 'vitest';

import {
  OPFS_BG_MEDIAN_FILENAME,
  OPFS_BG_PROBE_FILENAME,
  OPFS_JOB_LOCK_PREFIX,
  PipelineError,
} from '../../web/src/protocol.ts';
import {
  OpfsJobManager,
  type OpfsEnvironment,
} from '../../web/src/worker/opfs.ts';
import { FakeOpfsSystem } from './fake-opfs.ts';

async function expectPipelineError(
  promise: Promise<unknown>,
  expectedCode: string,
): Promise<PipelineError> {
  try {
    await promise;
  } catch (err) {
    expect(err).toBeInstanceOf(PipelineError);
    const pErr = err as PipelineError;
    expect(pErr.code).toBe(expectedCode);
    return pErr;
  }
  throw new Error(`Expected PipelineError(${expectedCode}), but promise resolved`);
}

describe('OpfsJobManager', () => {
  it('fails fast with UNSUPPORTED_BROWSER when required OPFS or Web Locks APIs are missing', async () => {
    const sys = new FakeOpfsSystem();

    await expectPipelineError(
      OpfsJobManager.create({
        getDirectory: undefined as unknown as OpfsEnvironment['getDirectory'],
        locks: sys.locks,
      }),
      'UNSUPPORTED_BROWSER',
    );

    await expectPipelineError(
      OpfsJobManager.create(
        sys.createEnvironment({
          jobId: 'cap-false',
          hasSyncAccessHandleSupport: () => false,
        }),
      ),
      'UNSUPPORTED_BROWSER',
    );

    const noSyncSys = new FakeOpfsSystem({ omitCreateSyncAccessHandle: true });
    await expectPipelineError(
      OpfsJobManager.create(noSyncSys.createEnvironment({ jobId: 'no-sync-method' })),
      'UNSUPPORTED_BROWSER',
    );
    // Lock and job dir must be cleaned up when startup probe fails.
    expect(noSyncSys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}no-sync-method`)).toBe(false);
    expect(noSyncSys.listDir('jobs')).toEqual([]);
  });

  it('maps SecurityError and NotAllowedError on getDirectory or createSyncAccessHandle to STORAGE_UNAVAILABLE', async () => {
    const secSys = new FakeOpfsSystem({
      failGetDirectoryWith: new DOMException('Private browsing disabled OPFS', 'SecurityError'),
    });
    await expectPipelineError(
      OpfsJobManager.create(secSys.createEnvironment({ jobId: 'sec-1' })),
      'STORAGE_UNAVAILABLE',
    );
    expect(secSys.locks.heldNames()).toEqual([]);

    const privateSafariSys = new FakeOpfsSystem({
      failCreateSyncAccessHandleWith: new DOMException(
        'SyncAccessHandle blocked in Private Browsing',
        'NotAllowedError',
      ),
    });
    await expectPipelineError(
      OpfsJobManager.create(privateSafariSys.createEnvironment({ jobId: 'safari-priv' })),
      'STORAGE_UNAVAILABLE',
    );
    expect(privateSafariSys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}safari-priv`)).toBe(false);
    expect(privateSafariSys.listDir('jobs')).toEqual([]);
  });

  it('performs multi-tab safe Web Lock orphan GC, preserving locked jobs and surviving NoModificationAllowedError', async () => {
    const sys = new FakeOpfsSystem({
      failRemoveEntryByName: new Map([
        [
          'raced-dir',
          new DOMException('Another handle opened concurrently', 'NoModificationAllowedError'),
        ],
      ]),
    });

    // Seed two truly orphaned job dirs and one raced locked dir.
    sys.seedFile('jobs/orphan-a/strips.rgb', new Uint8Array([1, 2, 3]));
    sys.seedFile('jobs/orphan-b/output-1.png', new Uint8Array([4, 5, 6]));
    sys.seedFile('jobs/raced-dir/strips.rgb', new Uint8Array([7, 8, 9]));

    // Start Tab 1 and keep its job active (holding its Web Lock and an active strips.rgb file).
    const tab1 = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'tab-1' }));
    const strip1 = await tab1.openStripHandle({ create: true });
    strip1.write(new Uint8Array([42, 43, 44]), { at: 0 });
    strip1.flush();

    // Seed another orphan after tab1 started so tab2's startup GC exercises everything together.
    sys.seedFile('jobs/orphan-c/strips.rgb', new Uint8Array([9, 9, 9]));

    // Start Tab 2 while Tab 1 holds both its Web Lock and an open SyncAccessHandle.
    const tab2 = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'tab-2' }));

    const gcReport = tab2.getStartupGcReport();
    expect(gcReport.deleted).toEqual(['orphan-c']);
    expect(gcReport.skippedLocked).toEqual(['tab-1']);
    expect(gcReport.skippedErrors).toEqual(['raced-dir']);

    // Tab 1's directory, lock, and open strip bytes are completely intact.
    expect(sys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}tab-1`)).toBe(true);
    expect(sys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}tab-2`)).toBe(true);
    expect(sys.listDir('jobs')).toEqual(['raced-dir', 'tab-1', 'tab-2']);
    expect(strip1.getSize()).toBe(3);

    // Tab 1's startup GC also deleted orphan-a and orphan-b while skipping raced-dir.
    expect([...tab1.getStartupGcReport().deleted].sort()).toEqual(['orphan-a', 'orphan-b']);
    expect(tab1.getStartupGcReport().skippedErrors).toEqual(['raced-dir']);

    // Disposing Tab 1 closes handles, deletes jobs/tab-1, and releases its Web Lock.
    await tab1.dispose();
    expect(sys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}tab-1`)).toBe(false);
    expect(sys.listDir('jobs')).toEqual(['raced-dir', 'tab-2']);

    await tab2.dispose();
    expect(sys.locks.heldNames()).toEqual([]);
    expect(sys.hasAnyOpenSyncHandles()).toBe(false);
  });

  it('enforces exclusive SyncAccessHandle ownership and rejects publishing an unclosed output handle', async () => {
    const sys = new FakeOpfsSystem();
    const mgr = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'excl-1' }));

    try {
      const strip = await mgr.openStripHandle({ create: true });
      strip.write(new Uint8Array([1, 2, 3, 4]), { at: 0 });

      // Double-opening strips.rgb must fail cleanly.
      await expectPipelineError(mgr.openStripHandle({ create: false }), 'STORAGE_IO_ERROR');

      // Underlying fake OPFS enforces Safari's NoModificationAllowedError on getFile() while open.
      const rawStripHandle = await sys.openFileHandle('jobs/excl-1/strips.rgb');
      await expect(rawStripHandle.getFile()).rejects.toMatchObject({
        name: 'NoModificationAllowedError',
      });

      // measureStripAndOutputBytes uses getSize() on the open handle without hitting getFile().
      expect(await mgr.measureStripAndOutputBytes()).toEqual({
        stripBytes: 4,
        outputBytes: 0,
      });

      mgr.closeStripHandle();
      const closedStripFile = await rawStripHandle.getFile();
      expect(closedStripFile.size).toBe(4);

      // Output generation cannot be committed while its SyncAccessHandle is still open.
      const gen1 = await mgr.allocateOutputGeneration('png');
      gen1.handle.write(new Uint8Array([137, 80, 78, 71]), { at: 0 });
      gen1.handle.flush();

      await expectPipelineError(
        mgr.commitOutputGeneration(gen1.generation, gen1.filename),
        'STORAGE_IO_ERROR',
      );

      // Closing handle first lets commit succeed and main-thread getFile() read cleanly.
      mgr.closeOutputHandle(gen1.filename);
      await mgr.commitOutputGeneration(gen1.generation, gen1.filename);

      const publishedFh = await sys.openFileHandle(`jobs/excl-1/${gen1.filename}`);
      const publishedFile = await publishedFh.getFile();
      expect(new Uint8Array(await publishedFile.arrayBuffer())).toEqual(
        new Uint8Array([137, 80, 78, 71]),
      );
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
    } finally {
      await mgr.dispose();
    }
  });

  it('publishes immutable generations, deletes superseded outputs, preserves prior generation on discard, and maps QuotaExceededError', async () => {
    const sys = new FakeOpfsSystem();
    const mgr = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'gen-1' }));

    try {
      // Generation 1: output-1.png
      const out1 = await mgr.allocateOutputGeneration('png');
      expect(out1).toMatchObject({ generation: 1, filename: 'output-1.png' });
      out1.handle.write(new Uint8Array([1, 1, 1, 1, 1]), { at: 0 });
      out1.handle.flush();
      mgr.closeOutputHandle(out1.filename);
      await mgr.commitOutputGeneration(out1.generation, out1.filename);

      expect(mgr.getActiveOutput()).toEqual({ generation: 1, filename: 'output-1.png' });
      expect(sys.listDir('jobs/gen-1')).toEqual(['output-1.png']);
      expect(await mgr.measureStripAndOutputBytes()).toEqual({
        stripBytes: 0,
        outputBytes: 5,
      });

      // Generation 2: output-2.jpg replaces output-1.png (output-1.png is deleted).
      const out2 = await mgr.allocateOutputGeneration('jpg');
      expect(out2).toMatchObject({ generation: 2, filename: 'output-2.jpg' });
      out2.handle.write(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), { at: 0 });
      out2.handle.flush();
      mgr.closeOutputHandle(out2.filename);
      await mgr.commitOutputGeneration(out2.generation, out2.filename);

      expect(mgr.getActiveOutput()).toEqual({ generation: 2, filename: 'output-2.jpg' });
      expect(sys.listDir('jobs/gen-1')).toEqual(['output-2.jpg']);
      expect(sys.readFileBytes('jobs/gen-1/output-1.png')).toBeNull();
      expect(sys.readFileBytes('jobs/gen-1/output-2.jpg')).toEqual(
        new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
      );

      // Generation 3 fails mid-write with QuotaExceededError -> discard deletes output-3.png and preserves output-2.jpg!
      sys.faults.failWriteByFilename = new Map([
        ['output-3.png', new DOMException('OPFS quota full', 'QuotaExceededError')],
      ]);
      const out3 = await mgr.allocateOutputGeneration('png');
      expect(out3.filename).toBe('output-3.png');
      expect(() => out3.handle.write(new Uint8Array([9, 9]), { at: 0 })).toThrow();
      await mgr.discardOutputGeneration(out3.filename);

      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(mgr.getActiveOutput()).toEqual({ generation: 2, filename: 'output-2.jpg' });
      expect(sys.listDir('jobs/gen-1')).toEqual(['output-2.jpg']);

      // Allocation hitting QuotaExceededError maps cleanly to STORAGE_QUOTA_EXCEEDED
      // and cleans up the newly created empty output-4.png file (zero leak!).
      sys.faults.failCreateSyncAccessHandleWith = new DOMException(
        'Quota exceeded opening handle',
        'QuotaExceededError',
      );
      await expectPipelineError(mgr.allocateOutputGeneration('png'), 'STORAGE_QUOTA_EXCEEDED');
      expect(sys.listDir('jobs/gen-1')).toEqual(['output-2.jpg']);
      // openStripHandle({ create: true }) failing on createSyncAccessHandle also cleans up empty strips.rgb.
      await expectPipelineError(mgr.openStripHandle({ create: true }), 'STORAGE_QUOTA_EXCEEDED');
      expect(sys.listDir('jobs/gen-1')).toEqual(['output-2.jpg']);
      sys.faults.failCreateSyncAccessHandleWith = undefined;

      // purgeJobFiles removes all job files cleanly.
      await mgr.purgeJobFiles();
      expect(mgr.getActiveOutput()).toBeNull();
      expect(sys.listDir('jobs/gen-1')).toEqual([]);
    } finally {
      await mgr.dispose();
    }
  });

  it('keeps newly committed output intact when removing superseded generation hits NoModificationAllowedError', async () => {
    const sys = new FakeOpfsSystem();
    const mgr = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'atomic-commit' }));

    try {
      // Generation 1 committed.
      const out1 = await mgr.allocateOutputGeneration('png');
      out1.handle.write(new Uint8Array([1, 2, 3]), { at: 0 });
      out1.handle.flush();
      mgr.closeOutputHandle(out1.filename);
      await mgr.commitOutputGeneration(out1.generation, out1.filename);

      // Simulate main thread or OS locking output-1.png during output-2.jpg commit.
      sys.faults.failRemoveEntryByName = new Map([
        [
          'output-1.png',
          new DOMException('File currently read by Share Sheet', 'NoModificationAllowedError'),
        ],
      ]);

      const out2 = await mgr.allocateOutputGeneration('jpg');
      out2.handle.write(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), { at: 0 });
      out2.handle.flush();
      mgr.closeOutputHandle(out2.filename);

      // Commit must succeed without throwing or deleting output-2.jpg.
      await mgr.commitOutputGeneration(out2.generation, out2.filename);

      expect(mgr.getActiveOutput()).toEqual({ generation: 2, filename: 'output-2.jpg' });
      expect(sys.readFileBytes('jobs/atomic-commit/output-2.jpg')).toEqual(
        new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
      );
      expect(sys.listDir('jobs/atomic-commit')).toEqual(['output-1.png', 'output-2.jpg']);
    } finally {
      sys.faults.failRemoveEntryByName = undefined;
      await mgr.dispose();
    }
  });

  it('guarantees idempotent dispose(), releases Web Lock even if handle.close() throws, and rejects post-dispose calls with STORAGE_UNAVAILABLE', async () => {
    const sys = new FakeOpfsSystem();
    const mgr = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'dispose-safe' }));

    const strip = await mgr.openStripHandle({ create: true });
    strip.write(new Uint8Array([1, 2, 3]), { at: 0 });
    const out1 = await mgr.allocateOutputGeneration('png');
    out1.handle.write(new Uint8Array([4, 5, 6]), { at: 0 });

    // Inject close() failure on strips.rgb — output-1.png must STILL be closed and Web Lock MUST be released!
    sys.faults.failCloseByFilename = new Map([
      ['strips.rgb', new DOMException('Simulated handle close failure', 'InvalidStateError')],
    ]);

    await mgr.dispose();
    // Idempotent second dispose must not throw.
    await mgr.dispose();

    expect(sys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}dispose-safe`)).toBe(false);
    expect(sys.locks.heldNames()).toEqual([]);

    // Verify output-1.png handle was closed (subsequent writes fail with InvalidStateError).
    expect(() => out1.handle.write(new Uint8Array([7]), { at: 0 })).toThrow();

    // Post-dispose operations fail fast with STORAGE_UNAVAILABLE.
    await expectPipelineError(mgr.openStripHandle({ create: false }), 'STORAGE_UNAVAILABLE');
    await expectPipelineError(mgr.openBgProbeHandle(), 'STORAGE_UNAVAILABLE');
    await expectPipelineError(mgr.openBgMedianHandle({ create: true }), 'STORAGE_UNAVAILABLE');
    await expectPipelineError(mgr.allocateOutputGeneration('png'), 'STORAGE_UNAVAILABLE');
    await expectPipelineError(mgr.commitOutputGeneration(1, 'output-1.png'), 'STORAGE_UNAVAILABLE');
    await expectPipelineError(mgr.gcOrphanJobs(), 'STORAGE_UNAVAILABLE');
  });

  it('manages probe_bg.rgb & bg_median.rgb handles, excludes them from strip/output byte counts, and cleans up on purge/dispose/quota', async () => {
    const sys = new FakeOpfsSystem();
    const mgr = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'bg-lifecycle' }));

    try {
      // 1. Open probe_bg.rgb and bg_median.rgb alongside strips.rgb.
      const strip = await mgr.openStripHandle({ create: true });
      strip.write(new Uint8Array([1, 2, 3, 4]), { at: 0 });
      const bgProbe = await mgr.openBgProbeHandle();
      bgProbe.write(new Uint8Array(64).fill(7), { at: 0 });
      bgProbe.flush();

      // Double-opening probe_bg.rgb fails cleanly.
      await expectPipelineError(mgr.openBgProbeHandle(), 'STORAGE_IO_ERROR');

      const bgMed = await mgr.openBgMedianHandle({ create: true });
      bgMed.write(new Uint8Array([10, 20, 30, 40, 50]), { at: 0 });
      bgMed.flush();

      // Double-opening bg_median.rgb fails cleanly.
      await expectPipelineError(mgr.openBgMedianHandle({ create: false }), 'STORAGE_IO_ERROR');

      // measureStripAndOutputBytes must strictly measure strips.rgb & active output, ignoring bg temp files!
      expect(await mgr.measureStripAndOutputBytes('stitch')).toEqual({
        stripBytes: 4,
        outputBytes: 0,
      });

      // closeAndDeleteBgProbe closes and deletes probe_bg.rgb while leaving bg_median.rgb intact.
      await mgr.closeAndDeleteBgProbe('stitch');
      expect(sys.readFileBytes(`jobs/bg-lifecycle/${OPFS_BG_PROBE_FILENAME}`)).toBeNull();

      // Closing and reopening bg_median.rgb read-only reads back exact bytes.
      mgr.closeBgMedianHandle();
      const bgMedRead = await mgr.openBgMedianHandle({ create: false });
      const readBuf = new Uint8Array(5);
      expect(bgMedRead.read(readBuf, { at: 0 })).toBe(5);
      expect(readBuf).toEqual(new Uint8Array([10, 20, 30, 40, 50]));

      // closeAndDeleteBgMedian closes and deletes bg_median.rgb.
      await mgr.closeAndDeleteBgMedian('stitch');
      expect(sys.readFileBytes(`jobs/bg-lifecycle/${OPFS_BG_MEDIAN_FILENAME}`)).toBeNull();

      // 2. Re-open both bg handles alongside strips.rgb & output-1.png; purgeJobFiles() closes ALL
      //    handles via safeCloseAllHandles() so WebKit never hits NoModificationAllowedError!
      await mgr.openBgProbeHandle();
      await mgr.openBgMedianHandle({ create: true });
      await mgr.allocateOutputGeneration('png');
      expect(sys.hasAnyOpenSyncHandles()).toBe(true);

      await mgr.purgeJobFiles();
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/bg-lifecycle')).toEqual([]);

      // 3. QuotaExceededError while opening probe_bg.rgb or bg_median.rgb cleans up newly created empty files!
      sys.faults.failCreateSyncAccessHandleWith = new DOMException(
        'Quota exceeded opening bg handle',
        'QuotaExceededError',
      );
      await expectPipelineError(mgr.openBgProbeHandle(), 'STORAGE_QUOTA_EXCEEDED');
      await expectPipelineError(
        mgr.openBgMedianHandle({ create: true }),
        'STORAGE_QUOTA_EXCEEDED',
      );
      expect(sys.listDir('jobs/bg-lifecycle')).toEqual([]);
      sys.faults.failCreateSyncAccessHandleWith = undefined;

      // 4. dispose() with open bg handles (even when close() throws on probe_bg.rgb) releases all remaining
      //    handles and Web Lock cleanly.
      const bgProbe2 = await mgr.openBgProbeHandle();
      bgProbe2.write(new Uint8Array([1, 2]), { at: 0 });
      const bgMed2 = await mgr.openBgMedianHandle({ create: true });
      bgMed2.write(new Uint8Array([3, 4]), { at: 0 });

      sys.faults.failCloseByFilename = new Map([
        [
          OPFS_BG_PROBE_FILENAME,
          new DOMException('Simulated bg probe close failure', 'InvalidStateError'),
        ],
      ]);

      await mgr.dispose();
      expect(sys.locks.isHeld(`${OPFS_JOB_LOCK_PREFIX}bg-lifecycle`)).toBe(false);
      expect(() => bgMed2.write(new Uint8Array([5]), { at: 0 })).toThrow();
    } finally {
      sys.faults.failCloseByFilename = undefined;
      sys.faults.failCreateSyncAccessHandleWith = undefined;
      await mgr.dispose();
    }
  });
});
