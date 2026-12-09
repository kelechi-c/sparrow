"""Stream BF16 safetensors weights to the GPU one module at a time.

Adapted from victoria:/data/projects/z-image/stream/engine.py (Shards, Group, Streamer).
Weights are never loaded into RAM as a whole: each module (a transformer block, a text-encoder
layer) is one or a few runs of bytes on disk, read with O_DIRECT into a pinned buffer, copied to
one of a few GPU slots on a side CUDA stream, and used while the next one loads. Modules that fit
in spare VRAM are pinned on the GPU for good ("resident"). With enough host RAM, streamed modules
can instead be kept in pinned RAM ("ram cache"), which removes the disk from the loop.
"""
import os

# Lets empty_cache() hand back pages of a segment that a few small long-lived tensors (RoPE tables,
# cuBLAS workspaces) still sit in; without it ~0.9 GB stays reserved between jobs. Must be set
# before CUDA initialises.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import collections
import itertools
import json
import os
import queue
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

DEV, DT = "cuda", torch.bfloat16
PAGE = 4096
ALIGN = 512        # PyTorch's CUDA allocator aligns to this too
CHUNK = 1 << 20    # 1 MiB keeps NVMe queue full without hitting max_sectors_kb/kyber stalls
READERS = 3        # Victoria's NVMe + concurrent H2D: 3x1MiB = 4.44 GB/s vs 2x8MiB = 3.69 GB/s


class Cancelled(Exception):
    pass


def page_up(n):
    return -(-n // PAGE) * PAGE


class Shards:
    """Where every tensor is in a folder of safetensors files, and how to read it."""

    def __init__(self, folder):
        self.where = {}  # name -> (fd, start, nbytes, shape)
        self.paths = {}
        for path in sorted(Path(folder).glob("*.safetensors")):
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            self.paths[fd] = path
            for name, t in header.items():
                if name == "__metadata__":
                    continue
                if t["dtype"] != "BF16":
                    raise ValueError(f"{name} is {t['dtype']}, expected BF16")
                a, b = t["data_offsets"]
                self.where[name] = (fd, 8 + n + a, b - a, t["shape"])
        if not self.where:
            raise FileNotFoundError(f"no safetensors files in {folder}")

    def read_tensor(self, name, device=DEV):
        """Buffered read of one (small) tensor."""
        fd, start, size, shape = self.where[name]
        with open(self.paths[fd], "rb") as f:
            f.seek(start)
            data = torch.frombuffer(bytearray(f.read(size)), dtype=DT).view(shape)
        return data.to(device)

    def read_rows(self, name, ids, device=DEV):
        """Read only some rows of a 2-D tensor, e.g. the token embeddings a prompt needs."""
        fd, start, _, (_, dim) = self.where[name]
        rows = bytearray()
        with open(self.paths[fd], "rb") as f:
            for i in ids:
                f.seek(start + int(i) * dim * 2)
                rows += f.read(dim * 2)
        return torch.frombuffer(rows, dtype=DT).view(len(ids), dim).to(device)

    def group(self, module, prefix):
        return Group(self, module, prefix)


class Group:
    """All the weights of one module, as page-aligned reads into one buffer."""

    def __init__(self, shards, module, prefix):
        by_file = collections.defaultdict(list)
        for name, p in module.named_parameters():
            fd, start, size, shape = shards.where[prefix + name]
            if list(p.shape) != shape:
                raise ValueError(f"{prefix}{name}: shape {shape} doesn't match the model's {list(p.shape)}")
            by_file[fd].append((start, size, name, shape))
        self.names = [prefix + n for n, _ in module.named_parameters()]
        # Disk reads start on a page, so tensors land in the staging buffer at odd addresses. The
        # copy to the GPU moves them to ALIGN boundaries, where PyTorch's own allocations start.
        self.reads, self.copies, self.params = [], [], []
        self.staging_size = self.size = 0
        for fd, items in by_file.items():
            items.sort()
            runs = []  # merge tensors that are (nearly) next to each other
            for item in items:
                if runs and item[0] - (runs[-1][-1][0] + runs[-1][-1][1]) < PAGE:
                    runs[-1].append(item)
                else:
                    runs.append([item])
            for run in runs:
                first = run[0][0] // PAGE * PAGE
                end = run[-1][0] + run[-1][1]
                self.reads.append((fd, first, self.staging_size, end - first))
                for start, size, name, shape in run:
                    src = self.staging_size + start - first
                    if self.copies and self.size % ALIGN == 0 and self.copies[-1][0] + self.copies[-1][2] == src:
                        self.copies[-1][2] += size
                    else:
                        self.size = -(-self.size // ALIGN) * ALIGN
                        self.copies.append([src, self.size, size])
                    owner, _, leaf = name.rpartition(".")
                    self.params.append((module.get_submodule(owner), leaf, self.size, size, shape))
                    self.size += size
                self.staging_size += page_up(end - first)
        self.chunks = [
            (fd, first + pos, at + pos, min(CHUNK, total - pos), page_up(min(CHUNK, total - pos)))
            for fd, first, at, total in self.reads
            for pos in range(0, total, CHUNK)
        ]
        self.module = module
        self.cached = None  # pinned RAM copy of the staging bytes, if RAM caching is on

    @staticmethod
    def _read_chunks(pool, view, chunks):
        n = len(chunks)
        cursor = itertools.count()

        def worker():
            while (i := next(cursor)) < n:
                fd, file_pos, buf_pos, need, length = chunks[i]
                got = os.preadv(fd, [view[buf_pos:buf_pos + length]], file_pos)
                if got < need:  # only the last page of a file may come back short
                    raise OSError(f"short read: {got} of {need} bytes at {file_pos}")

        workers = min(READERS, n)
        if workers <= 1:
            worker()
        else:
            futs = [pool.submit(worker) for _ in range(workers)]
            for f in futs:
                f.result()

    def read(self, pool, staging):
        """Fill a pinned buffer from disk."""
        self._read_chunks(pool, memoryview(staging.numpy()), self.chunks)

    @torch.inference_mode()
    def load_to_gpu(self, pool, copy_stream, window=64 << 20):
        """Stream this group straight from disk into a new GPU buffer using two small pinned
        windows (O_DIRECT + overlapped H2D), avoiding a full-group staging allocation."""
        gpu = torch.empty(self.size, dtype=torch.uint8, device=DEV)
        init_evt = torch.cuda.current_stream().record_event()
        win = page_up(min(window, max(r[3] for r in self.reads)))
        bufs = [torch.empty(win, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        views = [memoryview(b.numpy()) for b in bufs]
        evts = [None, None]
        idx = 0
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(init_evt)
        try:
            for fd, first, at, total in self.reads:
                for pos in range(0, total, win):
                    w_need = min(win, total - pos)
                    if evts[idx] is not None:
                        evts[idx].synchronize()
                    chunks = [
                        (fd, first + pos + c, c, min(CHUNK, w_need - c), page_up(min(CHUNK, w_need - c)))
                        for c in range(0, w_need, CHUNK)
                    ]
                    self._read_chunks(pool, views[idx], chunks)
                    w0, w1 = at + pos, at + pos + w_need
                    with torch.cuda.stream(copy_stream):
                        for s, d, n in self.copies:
                            lo, hi = max(s, w0), min(s + n, w1)
                            if lo < hi:
                                gpu[d + (lo - s):d + (hi - s)].copy_(bufs[idx][lo - w0:hi - w0], non_blocking=True)
                        evts[idx] = copy_stream.record_event()
                    idx ^= 1
        finally:
            copy_stream.synchronize()
        del views, bufs
        torch.accelerator.empty_host_cache()
        return gpu

    def bind(self, gpu):
        for owner, leaf, at, size, shape in self.params:
            owner._parameters[leaf] = torch.nn.Parameter(gpu[at:at + size].view(DT).view(shape), requires_grad=False)

    def unbind(self):
        for owner, leaf, _, _, shape in self.params:
            owner._parameters[leaf] = torch.nn.Parameter(torch.empty(shape, dtype=DT, device="meta"), requires_grad=False)


class Streamer:
    """Owns the GPU slots, the pinned staging buffers and the resident set for a list of groups.

    run(order) yields groups in order with their weights bound, loading ahead in a thread.
    """

    def __init__(self, groups, slots=2, staging=2):
        self.groups = list(groups)
        self.size = max(g.size for g in self.groups)
        self.copy_stream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(READERS)
        self.n_slots, self.n_staging = slots, staging
        self.staging_size = max(g.staging_size for g in self.groups)
        self.staging, self.slots = [], []
        self.next_staging = 0
        self.resident = {}
        self.want_resident = set()
        self.want_ram_cache = set()
        self.read_s = self.wait_s = 0.0
        self.bytes_read = 0

    # -- buffers --------------------------------------------------------------------------------

    def _ensure_buffers(self, need_slots=True, need_staging=True):
        if need_slots and not self.slots:
            self.slots = [torch.empty(self.size, dtype=torch.uint8, device=DEV) for _ in range(self.n_slots)]
        if need_staging and not self.staging:
            self.staging = [[torch.empty(self.staging_size, dtype=torch.uint8, pin_memory=True), None]
                            for _ in range(self.n_staging)]

    def free_slots(self):
        """Give the slot and staging memory back (residents stay)."""
        self.slots = []
        self.staging = []

    @torch.inference_mode()
    def _copy_to_gpu(self, group, src, gpu, after=None):
        with torch.cuda.stream(self.copy_stream):
            if after is not None:  # don't overwrite weights that are still in use
                self.copy_stream.wait_event(after)
            for s, d, n in group.copies:
                gpu[d:d + n].copy_(src[s:s + n], non_blocking=True)
            return self.copy_stream.record_event()

    @torch.inference_mode()
    def upload(self, group, gpu, after=None):
        """Read a group (disk or RAM cache) and start its copy to the GPU. Returns the copy's event."""
        if group.cached is not None:
            src, entry = group.cached, None
        else:
            if not self.staging:  # pinning a resident before any slot exists
                self.staging = [[torch.empty(self.staging_size, dtype=torch.uint8, pin_memory=True), None]
                                for _ in range(self.n_staging)]
            entry = self.staging[self.next_staging]
            self.next_staging = (self.next_staging + 1) % len(self.staging)
            if entry[1] is not None:
                entry[1].synchronize()  # its last copy must finish before the buffer is reused
            t = time.perf_counter()
            group.read(self.pool, entry[0])
            self.read_s += time.perf_counter() - t
            self.bytes_read += group.staging_size
            src = entry[0]
        event = self._copy_to_gpu(group, src, gpu, after)
        if entry is not None:
            entry[1] = event
        return event

    def pin(self, group):
        """Keep a group on the GPU for good."""
        if group in self.resident:
            return
        gpu = torch.empty(group.size, dtype=torch.uint8, device=DEV)
        self.upload(group, gpu).synchronize()
        group.bind(gpu)
        self.resident[group] = gpu

    def unpin_all(self):
        for g in self.resident:
            g.unbind()
        self.resident.clear()
        self.want_resident.clear()

    def cache_in_ram(self, groups):
        """Read groups once into pinned RAM, so later uploads skip the disk."""
        for g in groups:
            if g.cached is None and g not in self.resident:
                buf = torch.empty(g.staging_size, dtype=torch.uint8, pin_memory=True)
                g.read(self.pool, buf)
                g.cached = buf

    def drop_ram_cache(self):
        for g in self.groups:
            g.cached = None
        self.want_ram_cache.clear()

    # -- streaming ------------------------------------------------------------------------------

    def run(self, order, stop=lambda: False):
        """Yield each group in order, with its weights bound and ready. All of a group's work must
        be queued before asking for the next one; the previous slot is recycled at that point.

        Uses a two-stage pipeline:
          1. Disk reader fills pinned staging buffers (or populates inline RAM cache) without waiting
             for GPU slots.
          2. H2D uploader copies from staging or pinned RAM cache into GPU slots (or dedicated
             resident buffers for inline pinning).
        """
        known_res = set(self.resident)
        known_ram = {g for g in self.groups if g.cached is not None}
        main_plan = []   # (kind, group): kind in ("resident", "pin", "slot")
        disk_jobs = []   # (group, mode): mode in ("staging", "ram_cache")
        h2d_jobs = []    # (group, kind, from_disk): kind in ("pin", "slot")
        streamed_groups = set()
        need_slots = False
        need_staging = False

        for group in order:
            if group in known_res:
                main_plan.append(("resident", group))
            elif group in self.want_resident:
                known_res.add(group)
                from_disk = group not in known_ram
                main_plan.append(("pin", group))
                h2d_jobs.append((group, "pin", from_disk))
                if from_disk:
                    disk_jobs.append((group, "staging"))
                    need_staging = True
            elif group in known_ram:
                need_slots = True
                streamed_groups.add(group)
                main_plan.append(("slot", group))
                h2d_jobs.append((group, "slot", False))
            elif group in self.want_ram_cache:
                known_ram.add(group)
                need_slots = True
                streamed_groups.add(group)
                main_plan.append(("slot", group))
                h2d_jobs.append((group, "slot", True))
                disk_jobs.append((group, "ram_cache"))
            else:
                need_slots = True
                need_staging = True
                streamed_groups.add(group)
                main_plan.append(("slot", group))
                h2d_jobs.append((group, "slot", True))
                disk_jobs.append((group, "staging"))

        if not h2d_jobs:
            for _, group in main_plan:
                if stop():
                    raise Cancelled
                yield group
            return

        compute = torch.cuda.current_stream()
        self._ensure_buffers(need_slots=need_slots, need_staging=need_staging)
        pin_bufs = {g: torch.empty(g.size, dtype=torch.uint8, device=DEV)
                    for g, kind, _ in h2d_jobs if kind == "pin"}
        init_evt = compute.record_event()
        staging_free = queue.Queue()
        for entry in self.staging:
            staging_free.put((entry[0], entry[1]))
            entry[1] = None
        disk_q = queue.Queue(maxsize=max(2, self.n_staging + 2))
        slot_free = queue.Queue()
        for slot in self.slots:
            slot_free.put((slot, init_evt))
        gpu_ready = queue.Queue()
        ram_sizes = [g.staging_size for g, mode in disk_jobs if mode == "ram_cache"]
        ram_bufs = queue.Queue()
        quit_ = threading.Event()

        def ram_allocator():
            # Allocate & pin RAM-cache buffers in parallel with NVMe reads (~150 ms/block hidden)
            for sz in ram_sizes:
                if quit_.is_set():
                    return
                try:
                    buf = torch.empty(sz, dtype=torch.uint8, pin_memory=True)
                except (RuntimeError, MemoryError):
                    buf = None
                ram_bufs.put(buf)

        def put_disk(item):
            while not quit_.is_set():
                try:
                    disk_q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    pass
            return False

        def disk_reader():
            try:
                for group, mode in disk_jobs:
                    if quit_.is_set():
                        return
                    if mode == "ram_cache":
                        buf = ram_bufs.get()
                        if quit_.is_set():
                            return
                        if buf is not None:
                            is_staging = False
                        else:
                            if not self.staging:
                                self._ensure_buffers(need_slots=False, need_staging=True)
                                for entry in self.staging:
                                    staging_free.put((entry[0], None))
                            buf, last_copy = staging_free.get()
                            if buf is None or quit_.is_set():
                                return
                            if last_copy is not None:
                                last_copy.synchronize()
                            is_staging = True
                    else:
                        buf, last_copy = staging_free.get()
                        if buf is None or quit_.is_set():
                            return
                        if last_copy is not None:
                            last_copy.synchronize()
                        is_staging = True
                    t = time.perf_counter()
                    group.read(self.pool, buf)
                    self.read_s += time.perf_counter() - t
                    self.bytes_read += group.staging_size
                    if not is_staging:
                        group.cached = buf
                    if not put_disk((buf, is_staging)):
                        return
            except BaseException as e:
                put_disk((None, e))

        def h2d_uploader():
            try:
                for group, kind, from_disk in h2d_jobs:
                    if quit_.is_set():
                        return
                    if from_disk:
                        src, is_staging = disk_q.get()
                        if src is None:
                            if is_staging is not None:
                                gpu_ready.put((None, is_staging))
                            return
                    else:
                        src, is_staging = group.cached, False
                    if kind == "pin":
                        gpu, last_use = pin_bufs[group], init_evt
                    else:
                        gpu, last_use = slot_free.get()
                        if gpu is None or quit_.is_set():
                            return
                    if src is None:
                        # Fallback only if inline ram_cache allocation failed on an earlier pass
                        event = self.upload(group, gpu, last_use)
                    else:
                        event = self._copy_to_gpu(group, src, gpu, last_use)
                    if is_staging:
                        staging_free.put((src, event))
                    gpu_ready.put((gpu, event))
            except BaseException as e:
                gpu_ready.put((None, e))

        t_ram = threading.Thread(target=ram_allocator, daemon=True) if ram_sizes else None
        t_disk = threading.Thread(target=disk_reader, daemon=True) if disk_jobs else None
        t_h2d = threading.Thread(target=h2d_uploader, daemon=True)
        if t_ram is not None:
            t_ram.start()
        if t_disk is not None:
            t_disk.start()
        t_h2d.start()
        try:
            for kind, group in main_plan:
                if stop():
                    raise Cancelled
                if kind == "resident":
                    yield group
                    continue
                t = time.perf_counter()
                gpu, event = gpu_ready.get()
                self.wait_s += time.perf_counter() - t
                if gpu is None:
                    raise event
                compute.wait_event(event)
                group.bind(gpu)
                if kind == "pin":
                    self.resident[group] = gpu
                    yield group
                else:
                    yield group
                    slot_free.put((gpu, compute.record_event()))
        finally:
            quit_.set()
            staging_free.put((None, None))
            slot_free.put((None, None))
            while not disk_q.empty():
                try:
                    disk_q.get_nowait()
                except queue.Empty:
                    break
            try:
                disk_q.put_nowait((None, None))
            except queue.Full:
                pass
            ram_bufs.put(None)
            if t_ram is not None:
                t_ram.join()
            if t_disk is not None:
                t_disk.join()
            t_h2d.join()
            self.copy_stream.synchronize()
            compute.synchronize()
            for group in streamed_groups:
                if group not in self.resident:
                    group.unbind()

    def close(self):
        torch.cuda.synchronize()
        self.unpin_all()
        self.free_slots()
        self.drop_ram_cache()
        self.pool.shutdown()


class Streamed(torch.nn.Module):
    """Stands in for a module inside a stock model's ModuleList. Before each call it takes the next
    group from a feed (a Streamer.run generator) and checks it is this module's weights. Attribute
    reads fall through to the wrapped module, so model code that inspects blocks still works."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.feed = None
        self.runner = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["inner"], name)

    def forward(self, *args, **kwargs):
        group = next(self.feed)
        if group.module is not self.inner:
            raise RuntimeError("streaming order is out of step with the model's forward")
        if self.runner is not None:
            return self.runner(self.inner, *args, **kwargs)
        return self.inner(*args, **kwargs)
