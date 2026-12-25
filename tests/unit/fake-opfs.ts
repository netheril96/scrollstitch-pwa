import type {
  LockManagerLike,
  OpfsDirLike,
  OpfsEnvironment,
  OpfsFileHandleLike,
  OpfsRootLike,
  SyncAccessHandleLike,
} from '../../web/src/worker/opfs.ts';

export interface FakeOpfsFaults {
  failGetDirectoryWith?: Error | undefined;
  failCreateSyncAccessHandleWith?: Error | undefined;
  omitCreateSyncAccessHandle?: boolean | undefined;
  failRemoveEntryByName?: Map<string, Error> | undefined;
  failWriteByFilename?: Map<string, Error> | undefined;
  failCloseByFilename?: Map<string, Error> | undefined;
}

export class FakeLockManager implements LockManagerLike {
  private readonly held = new Set<string>();
  private readonly queues = new Map<string, Array<() => void>>();

  isHeld(name: string): boolean {
    return this.held.has(name);
  }

  heldNames(): string[] {
    return [...this.held];
  }

  async request<T>(
    name: string,
    options: { mode?: 'exclusive' | 'shared'; ifAvailable?: boolean },
    callback: (lock: unknown | null) => Promise<T> | T,
  ): Promise<T> {
    if (options.ifAvailable) {
      if (this.held.has(name)) {
        return await callback(null);
      }
      this.held.add(name);
      try {
        return await callback({ name, mode: options.mode ?? 'exclusive' });
      } finally {
        this.release(name);
      }
    }

    if (this.held.has(name)) {
      await new Promise<void>((resolve) => {
        const list = this.queues.get(name) ?? [];
        list.push(resolve);
        this.queues.set(name, list);
      });
    }

    this.held.add(name);
    try {
      return await callback({ name, mode: options.mode ?? 'exclusive' });
    } finally {
      this.release(name);
    }
  }

  private release(name: string): void {
    const waiters = this.queues.get(name);
    if (waiters && waiters.length > 0) {
      const next = waiters.shift()!;
      if (waiters.length === 0) {
        this.queues.delete(name);
      }
      this.held.delete(name);
      next();
      return;
    }
    this.held.delete(name);
  }
}

class FakeSyncAccessHandleImpl implements SyncAccessHandleLike {
  private readonly fileNode: FakeFileNode;
  private readonly faults: FakeOpfsFaults;
  private closed = false;

  constructor(fileNode: FakeFileNode, faults: FakeOpfsFaults) {
    this.fileNode = fileNode;
    this.faults = faults;
  }

  read(buffer: Uint8Array, options?: { at?: number }): number {
    this.assertOpen();
    const at = options?.at ?? 0;
    if (at >= this.fileNode.size || buffer.length === 0) {
      return 0;
    }
    const n = Math.min(buffer.length, this.fileNode.size - at);
    buffer.set(this.fileNode.data.subarray(at, at + n), 0);
    return n;
  }

  write(buffer: Uint8Array, options?: { at?: number }): number {
    this.assertOpen();
    const injected = this.faults.failWriteByFilename?.get(this.fileNode.name);
    if (injected) {
      throw injected;
    }
    const at = options?.at ?? 0;
    if (buffer.length === 0) {
      return 0;
    }
    const end = at + buffer.length;
    this.fileNode.ensureCapacity(end);
    this.fileNode.data.set(buffer, at);
    if (end > this.fileNode.size) {
      this.fileNode.size = end;
    }
    return buffer.length;
  }

  getSize(): number {
    this.assertOpen();
    return this.fileNode.size;
  }

  truncate(newSize: number): void {
    this.assertOpen();
    if (newSize > this.fileNode.size) {
      this.fileNode.ensureCapacity(newSize);
      this.fileNode.data.fill(0, this.fileNode.size, newSize);
    }
    this.fileNode.size = newSize;
  }

  flush(): void {
    this.assertOpen();
  }

  close(): void {
    if (this.closed) {
      return;
    }
    this.closed = true;
    const injected = this.faults.failCloseByFilename?.get(this.fileNode.name);
    if (injected) {
      throw injected;
    }
    this.fileNode.openSyncHandles -= 1;
  }

  private assertOpen(): void {
    if (this.closed) {
      throw new DOMException('SyncAccessHandle has been closed', 'InvalidStateError');
    }
  }
}

class FakeFileNode {
  readonly kind = 'file' as const;
  readonly name: string;
  data: Uint8Array;
  size: number;
  openSyncHandles = 0;

  constructor(name: string, initial?: Uint8Array) {
    this.name = name;
    if (initial) {
      this.data = new Uint8Array(initial);
      this.size = initial.length;
    } else {
      this.data = new Uint8Array(0);
      this.size = 0;
    }
  }

  ensureCapacity(required: number): void {
    if (required <= this.data.length) return;
    let cap = Math.max(256, this.data.length);
    while (cap < required) {
      cap *= 2;
    }
    const next = new Uint8Array(cap);
    next.set(this.data.subarray(0, this.size), 0);
    this.data = next;
  }

  snapshot(): Uint8Array {
    return this.data.slice(0, this.size);
  }
}

class FakeDirNode {
  readonly kind = 'directory' as const;
  readonly name: string;
  readonly children = new Map<string, FakeDirNode | FakeFileNode>();

  constructor(name: string) {
    this.name = name;
  }

  hasAnyOpenHandles(): boolean {
    for (const child of this.children.values()) {
      if (child.kind === 'file') {
        if (child.openSyncHandles > 0) return true;
      } else if (child.hasAnyOpenHandles()) {
        return true;
      }
    }
    return false;
  }
}

class FakeFileHandle implements OpfsFileHandleLike {
  readonly kind = 'file' as const;
  readonly name: string;
  private readonly node: FakeFileNode;
  private readonly faults: FakeOpfsFaults;

  constructor(node: FakeFileNode, faults: FakeOpfsFaults) {
    this.name = node.name;
    this.node = node;
    this.faults = faults;
    if (faults.omitCreateSyncAccessHandle) {
      Object.defineProperty(this, 'createSyncAccessHandle', {
        value: undefined,
        configurable: true,
      });
    }
  }

  async createSyncAccessHandle(): Promise<SyncAccessHandleLike> {
    if (this.faults.failCreateSyncAccessHandleWith) {
      throw this.faults.failCreateSyncAccessHandleWith;
    }
    if (this.node.openSyncHandles > 0) {
      throw new DOMException(
        `File '${this.node.name}' already has an exclusive SyncAccessHandle open`,
        'NoModificationAllowedError',
      );
    }
    this.node.openSyncHandles += 1;
    return new FakeSyncAccessHandleImpl(this.node, this.faults);
  }

  async getFile(): Promise<File> {
    if (this.node.openSyncHandles > 0) {
      throw new DOMException(
        `Cannot read '${this.node.name}' via getFile() while SyncAccessHandle is open`,
        'NoModificationAllowedError',
      );
    }
    const copy = this.node.snapshot();
    return new File([copy], this.node.name);
  }
}

class FakeDirHandle implements OpfsDirLike {
  readonly kind = 'directory' as const;
  readonly name: string;
  private readonly node: FakeDirNode;
  private readonly faults: FakeOpfsFaults;

  constructor(node: FakeDirNode, faults: FakeOpfsFaults) {
    this.name = node.name;
    this.node = node;
    this.faults = faults;
  }

  async getDirectoryHandle(
    name: string,
    options?: { create?: boolean },
  ): Promise<OpfsDirLike> {
    const existing = this.node.children.get(name);
    if (existing) {
      if (existing.kind !== 'directory') {
        throw new DOMException(`'${name}' is not a directory`, 'TypeMismatchError');
      }
      return new FakeDirHandle(existing, this.faults);
    }
    if (!options?.create) {
      throw new DOMException(`Directory '${name}' not found`, 'NotFoundError');
    }
    const created = new FakeDirNode(name);
    this.node.children.set(name, created);
    return new FakeDirHandle(created, this.faults);
  }

  async getFileHandle(
    name: string,
    options?: { create?: boolean },
  ): Promise<OpfsFileHandleLike> {
    const existing = this.node.children.get(name);
    if (existing) {
      if (existing.kind !== 'file') {
        throw new DOMException(`'${name}' is not a file`, 'TypeMismatchError');
      }
      return new FakeFileHandle(existing, this.faults);
    }
    if (!options?.create) {
      throw new DOMException(`File '${name}' not found`, 'NotFoundError');
    }
    const created = new FakeFileNode(name);
    this.node.children.set(name, created);
    return new FakeFileHandle(created, this.faults);
  }

  async removeEntry(name: string, options?: { recursive?: boolean }): Promise<void> {
    const injected = this.faults.failRemoveEntryByName?.get(name);
    if (injected) {
      throw injected;
    }

    const existing = this.node.children.get(name);
    if (!existing) {
      throw new DOMException(`Entry '${name}' not found`, 'NotFoundError');
    }

    if (existing.kind === 'file') {
      if (existing.openSyncHandles > 0) {
        throw new DOMException(
          `Cannot remove locked file '${name}'`,
          'NoModificationAllowedError',
        );
      }
      this.node.children.delete(name);
      return;
    }

    if (existing.children.size > 0 && !options?.recursive) {
      throw new DOMException(
        `Directory '${name}' is not empty`,
        'InvalidModificationError',
      );
    }
    if (existing.hasAnyOpenHandles()) {
      throw new DOMException(
        `Cannot remove directory '${name}' containing open SyncAccessHandle`,
        'NoModificationAllowedError',
      );
    }
    this.node.children.delete(name);
  }

  async *entries(): AsyncIterableIterator<[string, OpfsDirLike | OpfsFileHandleLike]> {
    // Snapshot entries so removing during iteration behaves predictably.
    const snapshot = [...this.node.children.entries()];
    for (const [entryName, child] of snapshot) {
      if (child.kind === 'directory') {
        yield [entryName, new FakeDirHandle(child, this.faults)];
      } else {
        yield [entryName, new FakeFileHandle(child, this.faults)];
      }
    }
  }
}

export class FakeOpfsSystem {
  readonly rootNode = new FakeDirNode('');
  readonly locks = new FakeLockManager();
  readonly faults: FakeOpfsFaults;

  constructor(faults: FakeOpfsFaults = {}) {
    this.faults = faults;
  }

  createEnvironment(options?: {
    jobId?: string;
    hasSyncAccessHandleSupport?: () => boolean;
  }): OpfsEnvironment {
    const env: OpfsEnvironment = {
      getDirectory: async (): Promise<OpfsRootLike> => {
        if (this.faults.failGetDirectoryWith) {
          throw this.faults.failGetDirectoryWith;
        }
        return new FakeDirHandle(this.rootNode, this.faults);
      },
      locks: this.locks,
      ...(options?.jobId ? { generateJobId: () => options.jobId! } : {}),
      ...(options?.hasSyncAccessHandleSupport
        ? { hasSyncAccessHandleSupport: options.hasSyncAccessHandleSupport }
        : {}),
    };
    return env;
  }

  seedFile(relPath: string, bytes: Uint8Array): void {
    const parts = relPath.split('/').filter(Boolean);
    if (parts.length === 0) {
      throw new Error('seedFile requires a non-empty path');
    }
    let dir = this.rootNode;
    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i]!;
      let child = dir.children.get(seg);
      if (!child) {
        child = new FakeDirNode(seg);
        dir.children.set(seg, child);
      }
      if (child.kind !== 'directory') {
        throw new Error(`Path segment '${seg}' is a file`);
      }
      dir = child;
    }
    const fileName = parts[parts.length - 1]!;
    dir.children.set(fileName, new FakeFileNode(fileName, bytes));
  }

  listDir(relPath: string): string[] {
    const parts = relPath.split('/').filter(Boolean);
    let cur: FakeDirNode | FakeFileNode | undefined = this.rootNode;
    for (const seg of parts) {
      if (!cur || cur.kind !== 'directory') return [];
      cur = cur.children.get(seg);
    }
    if (!cur || cur.kind !== 'directory') return [];
    return [...cur.children.keys()].sort();
  }

  readFileBytes(relPath: string): Uint8Array | null {
    const parts = relPath.split('/').filter(Boolean);
    let cur: FakeDirNode | FakeFileNode | undefined = this.rootNode;
    for (const seg of parts) {
      if (!cur || cur.kind !== 'directory') return null;
      cur = cur.children.get(seg);
    }
    if (!cur || cur.kind !== 'file') return null;
    return cur.snapshot();
  }

  async openFileHandle(relPath: string): Promise<OpfsFileHandleLike> {
    const parts = relPath.split('/').filter(Boolean);
    let dir: OpfsDirLike = new FakeDirHandle(this.rootNode, this.faults);
    for (let i = 0; i < parts.length - 1; i++) {
      dir = await dir.getDirectoryHandle(parts[i]!, { create: false });
    }
    return dir.getFileHandle(parts[parts.length - 1]!, { create: false });
  }

  hasAnyOpenSyncHandles(): boolean {
    return this.rootNode.hasAnyOpenHandles();
  }
}
