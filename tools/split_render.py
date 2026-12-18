"""Split one render's samples across several workers and merge the frames. Stdlib only.

br run --split N renders the frame as N independent parts, each a full-frame render with its own
sample count and seed, and merges them into the frame a single render of all the samples
estimates:

  part k (k = 0 .. N-1) renders spp_k = spp // N, plus one when k < spp % N, samples
  with seed_k = (seed + k * 2654435761) mod 2^31, so part 0 keeps the requested seed and no two
  parts share a seed (2654435761 is odd, so seed_k repeats only after 2^31 parts).

  frame = (sum over k of spp_k * part_k) / spp, accumulated per channel in double precision in
  part order and rounded once to float32.

Every sample of the request is counted exactly once and weighted by 1/spp, so the merged frame
is an unbiased estimate of the same image. It is not bit-identical to an unsplit render (except
with N = 1), because each part scrambles its own Sobol sequence. The plan depends only on spp,
seed and N, never on which or how many workers take part, so a repeat with the same backend and
devices reproduces the frame exactly.

br run --split-sequence N splits the same budget along one sample sequence instead: part k renders
the spp_k samples at indices start_k .. start_k + spp_k - 1 of the unsplit render's sequence, with
start_k = spp_0 + ... + spp_(k-1), the original seed and the full spp as the sequence length, so
the parts tile [0, spp) exactly once and keep its stratification. The merge is the same weighted
sum. It needs workers and renderers that accept --sample-range START TOTAL; see
tools/dispatch.py.

Scheduling is a shared queue: each worker takes the next part when it is free, so faster
workers take more parts. When the queue is empty, an idle worker also starts a second copy of a
straggler, a part still running elsewhere for over 1.5 times the median time of the finished
parts and at least a second, preferring the fastest idle worker (at most two copies, never on
the same worker); the first copy to
finish is used and the other is cancelled, so a straggler cannot hold the frame and no part ever
counts twice. A part whose worker fails goes back to the queue for another worker. A worker that
fails twice in a row is dropped. The render fails when the same part fails on three workers that
ran it (the job itself is broken), when every worker is dropped, when no remaining worker may take
a part, or at the deadline. A worker that could not be reached or dropped the connection (attempt
raises WorkerLost) says nothing about the part: it never runs that part again and counts towards
its own drop, but not towards the part's three.
"""
import array
import collections
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

GOLDEN = 2654435761
SEEDS = 1 << 31
MAX_PARTS = 1024
WORKER_FAILURES = 2
PART_FAILURES = 3
COPIES = 2
# A part is a straggler once it has run this much longer than the median finished part.
STRAGGLER = 1.5
MIN_STRAGGLER = 1.0


class WorkerLost(RuntimeError):
    """attempt() could not reach the worker, or lost it mid-part; the part itself may be fine."""


class SplitError(Exception):
    def __init__(self, message, status=1):
        super().__init__(message)
        self.status = status


class Cancelled(Exception):
    """The run was stopped by the caller (Ctrl-C or a signal)."""


def plan(spp, seed, parts):
    """[(k, spp_k, seed_k)] for a split of spp samples and seed into parts parts."""
    if not 1 <= parts <= min(spp, MAX_PARTS):
        raise SplitError(f"--split must be from 1 to {min(spp, MAX_PARTS)} (at most spp "
                         f"and {MAX_PARTS}), got {parts}", 2)
    base, extra = divmod(spp, parts)
    return [(k, base + (k < extra), (seed + k * GOLDEN) % SEEDS) for k in range(parts)]


def sequence_plan(spp, seed, parts):
    """[(k, spp_k, seed, start_k)]: the same budgets as plan, as consecutive ranges of one
    sequence that keep the requested seed. start_0 = 0 and start_k + spp_k = start_(k+1)."""
    if not 1 <= parts <= min(spp, MAX_PARTS):
        raise SplitError(f"--split-sequence must be from 1 to {min(spp, MAX_PARTS)} (at most "
                         f"spp and {MAX_PARTS}), got {parts}", 2)
    out, start = [], 0
    for k, count, _ in plan(spp, seed, parts):
        out.append((k, count, seed, start))
        start += count
    return out


def read_pfm(path, width, height):
    """The float32 RGB values of a br PFM frame as an array('f') in file order."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"PF":
            raise SplitError(f"{path.name}: not an RGB PFM frame")
        try:
            w, h = map(int, f.readline().split())
            scale = float(f.readline())
        except ValueError:
            raise SplitError(f"{path.name}: malformed PFM header")
        if (w, h) != (width, height):
            raise SplitError(f"{path.name}: frame is {w}x{h}, expected {width}x{height}")
        data = array.array("f")
        raw = f.read()
    if len(raw) != 12 * width * height:
        raise SplitError(f"{path.name}: frame has {len(raw)} bytes of pixels, expected "
                         f"{12 * width * height}")
    data.frombytes(raw)
    if (scale < 0) != (sys.byteorder == "little"):
        data.byteswap()
    return data


class Accumulator:
    """The running sum of spp_k * part_k in double precision, one part frame in memory at a time.

    Parts must be added in part order; values() then gives (sum) / spp rounded once to float32.
    """

    def __init__(self, size):
        try:
            import numpy
        except ImportError:
            numpy = None
        self.numpy = numpy
        self.total = (numpy.zeros(size, dtype=numpy.float64) if numpy is not None
                      else array.array("d", bytes(8 * size)))

    def add(self, count, frame):
        """Fold in one part frame, an array('f') of native floats, rendered with count samples."""
        numpy, weight = self.numpy, float(count)
        if numpy is not None:
            self.total += weight * numpy.frombuffer(frame, dtype=numpy.float32).astype(numpy.float64)
        else:
            total = self.total
            for i, value in enumerate(frame):
                total[i] += weight * value

    def values(self, spp):
        """The merged frame as an array('f') in little-endian file order."""
        if self.numpy is not None:
            out = array.array("f", (self.total / float(spp)).astype(self.numpy.float32).tobytes())
        else:
            out = array.array("f", (value / spp for value in self.total))
        if sys.byteorder != "little":
            out.byteswap()
        return out


def merge(frames, spp):
    """(sum of spp_k * frame_k) / spp for [(spp_k, array('f'))] in part order."""
    total = Accumulator(len(frames[0][1]))
    for count, frame in frames:
        total.add(count, frame)
    return total.values(spp)


def frame_bytes(width, height, values):
    return f"PF\n{width} {height}\n-1.0\n".encode() + values.tobytes()


def publish(output, data):
    """Write data to output atomically, never replacing a file that is already there."""
    fd, temp = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(temp, 0o666 & ~mask)
        try:
            os.link(temp, output)
        except FileExistsError:
            raise SplitError(f"{output} appeared while the job ran; kept it and dropped the result")
    finally:
        Path(temp).unlink(missing_ok=True)


class Scheduler:
    """Hand parts to workers until every part has exactly one accepted frame.

    attempt(worker, part, path, cancel) renders part to the new file path or raises; it must
    return promptly once cancel is set. Workers are opaque labels, one thread each, listed in
    order of preference: a straggler copy goes to the first idle one.
    """

    def __init__(self, parts, workers, attempt, folder, *, log, stop):
        self.parts, self.workers, self.attempt = parts, list(workers), attempt
        self.folder, self.log, self.stop = Path(folder), log, stop
        self.cond = threading.Condition()
        self.pending = collections.deque(p[0] for p in parts)
        self.running = collections.defaultdict(list)  # part -> [(worker, event, start)]
        self.done = {}  # part -> (path, worker)
        self.failed = collections.defaultdict(set)  # part -> workers it failed on
        self.broken = collections.defaultdict(set)  # part -> workers that ran it and failed
        self.streak = collections.Counter()
        self.dropped = set()
        self.fatal = None
        self.serial = 0
        self.counts = collections.Counter()
        self.times = []
        self.idle = set()

    def _next(self, worker):
        """(part, copy) for worker, None to wait, or False to stop. Holds cond."""
        if self.fatal or self.stop.is_set() or len(self.done) == len(self.parts):
            return False
        if worker in self.dropped:
            return False
        for part in self.pending:
            if worker not in self.failed[part]:
                self.pending.remove(part)
                return part, False
        # Duplicate the longest-running straggler another worker holds, if this worker may and
        # no worker listed before it (a preferred, faster one) is idle and could take it instead.
        if not self.times:
            return None
        times = sorted(self.times)
        limit = max(MIN_STRAGGLER, STRAGGLER * times[len(times) // 2])
        now = time.monotonic()

        def eligible(who, part):
            runs = self.running[part]
            return (who not in self.failed[part] and len(runs) < COPIES
                    and all(w != who for w, _, _ in runs))

        choices = [(min(s for _, _, s in runs), part) for part, runs in self.running.items()
                   if runs and part not in self.done and now - min(s for _, _, s in runs) > limit
                   and eligible(worker, part)]
        if not choices:
            return None
        part = min(choices)[1]
        if any(w in self.idle and w not in self.dropped and eligible(w, part)
               for w in self.workers[:self.workers.index(worker)]):
            return None
        return part, True

    def _stuck(self):
        """Why no live worker can finish the remaining parts, or None. Holds cond."""
        live = [w for w in self.workers if w not in self.dropped]
        if not live:
            return "every worker failed"
        if any(self.running.values()):
            return None
        for part in self.pending:
            if all(w in self.failed[part] for w in live):
                return f"part {part} failed on every remaining worker"
        return None

    def _work(self, worker):
        while True:
            with self.cond:
                while (choice := self._next(worker)) is None:
                    self.idle.add(worker)
                    self.cond.wait(0.5)
                self.idle.discard(worker)
                if choice is False:
                    return
                part, copy = choice
                cancel = threading.Event()
                start = time.monotonic()
                self.running[part].append((worker, cancel, start))
                self.serial += 1
                path = self.folder / f"part-{part}-{self.serial}.pfm"
            label = "copy of part" if copy else "part"
            self.log(f"{label} {part + 1}/{len(self.parts)} -> {worker}")
            error = None
            try:
                self.attempt(worker, self.parts[part], path, cancel)
            except BaseException as exc:  # noqa: BLE001 - every outcome is recorded below
                error = exc
            with self.cond:
                self.running[part] = [r for r in self.running[part] if r[1] is not cancel]
                if cancel.is_set() or self.stop.is_set():
                    path.unlink(missing_ok=True)
                elif error is None and part not in self.done:
                    self.done[part] = (path, worker)
                    self.times.append(time.monotonic() - start)
                    self.counts[worker] += 1
                    self.streak[worker] = 0
                    for _, other, _ in self.running[part]:
                        other.set()
                    self.log(f"part {part + 1}/{len(self.parts)} done on {worker} in "
                             f"{time.monotonic() - start:.1f} s")
                elif error is None:
                    path.unlink(missing_ok=True)
                elif isinstance(error, TimeoutError):
                    self.fatal = self.fatal or error
                elif not isinstance(error, Exception):
                    self.fatal = self.fatal or error
                else:
                    path.unlink(missing_ok=True)
                    self.failed[part].add(worker)
                    self.streak[worker] += 1
                    self.log(f"part {part + 1}/{len(self.parts)} failed on {worker}: "
                             f"{str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__}")
                    if self.streak[worker] >= WORKER_FAILURES:
                        self.dropped.add(worker)
                        self.log(f"dropped {worker} after {WORKER_FAILURES} failures in a row")
                    if not isinstance(error, WorkerLost):
                        self.broken[part].add(worker)
                    if len(self.broken[part]) >= PART_FAILURES:
                        self.fatal = self.fatal or error
                    if (part not in self.done and not self.running[part]
                            and part not in self.pending):
                        self.pending.appendleft(part)
                    self.last_error = (worker, error)
                self.cond.notify_all()

    def run(self, consume=None):
        """{part: path} once every part is done. Raises the failure, or Cancelled.

        consume(part, path), when given, is called from this thread outside the lock for each
        part in part order as soon as that part and every earlier one are done, while later
        parts still render; whatever it raises stops every worker and is raised here.
        """
        self.last_error = None
        threads = [threading.Thread(target=self._work, args=(w,), daemon=True,
                                    name=f"split-{w}") for w in self.workers]
        for thread in threads:
            thread.start()
        consumed = 0
        try:
            while True:
                ready = None
                with self.cond:
                    if self.fatal or self.stop.is_set():
                        break
                    if consume is not None and consumed < len(self.parts) \
                            and self.parts[consumed][0] in self.done:
                        ready = self.parts[consumed], self.done[self.parts[consumed][0]][0]
                    elif len(self.done) == len(self.parts) and (
                            consume is None or consumed == len(self.parts)):
                        break
                    else:
                        why = self._stuck()
                        if why:
                            self.fatal = SplitError(self._failure(why))
                            break
                        if not any(t.is_alive() for t in threads) \
                                and len(self.done) < len(self.parts):
                            self.fatal = SplitError(self._failure("every worker stopped"))
                            break
                        self.cond.wait(0.2)
                        continue
                consume(*ready)
                consumed += 1
        except BaseException:
            self.stop.set()
            raise
        finally:
            with self.cond:
                if len(self.done) < len(self.parts) or consumed < len(self.parts) and consume:
                    self.stop.set()
                for runs in self.running.values():
                    for _, cancel, _ in runs:
                        cancel.set()
                self.cond.notify_all()
            for thread in threads:
                thread.join()
        if self.fatal:
            raise self.fatal
        if len(self.done) < len(self.parts) or consume is not None and consumed < len(self.parts):
            raise Cancelled()
        return {part: path for part, (path, _) in self.done.items()}

    def _failure(self, why):
        if self.last_error:
            worker, error = self.last_error
            text = str(error).strip().splitlines()
            return f"{why}; last error on {worker}: {text[-1] if text else type(error).__name__}"
        return why
