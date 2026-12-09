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

    def read(self, pool, staging):
        """Fill a pinned buffer from disk."""
        view = memoryview(staging.numpy())
        chunks = self.chunks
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

    def __init__(self, groups, slots=3, staging=2):
        self.groups = list(groups)
        self.size = max(g.size for g in self.groups)
        self.copy_stream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(READERS)
        self.n_slots, self.n_staging = slots, staging
        self.staging_size = max(g.staging_size for g in self.groups)
        self.staging, self.slots = [], []
        self.next_staging = 0
        self.resident = {}
        self.read_s = self.wait_s = 0.0
        self.bytes_read = 0

    # -- buffers --------------------------------------------------------------------------------

    def _ensure_buffers(self):
        streamed = [g for g in self.groups if g not in self.resident]
        if not streamed:
            return
        if not self.slots:
            self.slots = [torch.empty(self.size, dtype=torch.uint8, device=DEV) for _ in range(self.n_slots)]
        if not self.staging and any(g.cached is None for g in streamed):
            self.staging = [[torch.empty(self.staging_size, dtype=torch.uint8, pin_memory=True), None]
                            for _ in range(self.n_staging)]

    def free_slots(self):
        """Give the slot and staging memory back (residents stay)."""
        self.slots = []
        self.staging = []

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
        with torch.cuda.stream(self.copy_stream):
            if after is not None:  # don't overwrite weights that are still in use
                self.copy_stream.wait_event(after)
            for s, d, n in group.copies:
                gpu[d:d + n].copy_(src[s:s + n], non_blocking=True)
            event = self.copy_stream.record_event()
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

    # -- streaming ------------------------------------------------------------------------------

    def run(self, order, stop=lambda: False):
        """Yield each group in order, with its weights bound and ready. All of a group's work must
        be queued before asking for the next one; the previous slot is recycled at that point."""
        self._ensure_buffers()
        streamed = [g for g in order if g not in self.resident]
        free, ready = queue.Queue(), queue.Queue()
        quit_ = threading.Event()
        for slot in self.slots:
            free.put((slot, None))

        def loader():
            try:
                for group in streamed:
                    slot, last_use = free.get()
                    if slot is None or quit_.is_set():
                        return
                    ready.put((slot, self.upload(group, slot, last_use)))
            except BaseException as e:  # hand it to the main thread
                ready.put((None, e))

        thread = threading.Thread(target=loader, daemon=True)
        thread.start()
        compute = torch.cuda.current_stream()
        try:
            for group in order:
                if stop():
                    raise Cancelled
                if group in self.resident:
                    yield group
                    continue
                t = time.perf_counter()
                slot, event = ready.get()
                self.wait_s += time.perf_counter() - t
                if slot is None:
                    raise event
                compute.wait_event(event)
                group.bind(slot)
                yield group
                free.put((slot, compute.record_event()))
        finally:
            quit_.set()
            free.put((None, None))
            thread.join()
            self.copy_stream.synchronize()
            compute.synchronize()
            for group in set(streamed):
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

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["inner"], name)

    def forward(self, *args, **kwargs):
        group = next(self.feed)
        if group.module is not self.inner:
            raise RuntimeError("streaming order is out of step with the model's forward")
        return self.inner(*args, **kwargs)
