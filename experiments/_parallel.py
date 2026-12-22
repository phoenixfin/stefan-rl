"""Tiny order-preserving parallel map built on subprocesses (no multiprocessing queues).

A script that uses it accepts `--workers N`.  With N > 1 it relaunches itself N times with
`--shard k --nshards N`; shard k runs jobs[k::N] and pickles its results; the parent merges them back
into the original job order.  Works the same on Windows, Linux and in locked-down sandboxes.
"""
import os
import pickle
import subprocess
import sys
import tempfile


def add_args(ap):
    ap.add_argument("--workers", type=int, default=1, help="number of parallel worker processes")
    ap.add_argument("--shard", type=int, default=None, help="internal: worker index")
    ap.add_argument("--nshards", type=int, default=1, help="internal: number of workers")
    ap.add_argument("--parts-dir", default=None, help="internal: scratch directory for shard results")
    ap.add_argument("--merge", action="store_true",
                    help="do not compute: merge the part files that `--shard` runs left in --parts-dir "
                         "(for environments where a script cannot spawn its own workers)")


def _merge(jobs, n, parts_dir):
    parts = []
    for k in range(n):
        path = os.path.join(parts_dir, f"part_{k}.pkl")
        if not os.path.exists(path):
            raise RuntimeError(f"missing shard result {path}")
        with open(path, "rb") as f:
            parts.append(pickle.load(f))
    return [parts[i % n][i // n] for i in range(len(jobs))]


def pmap(fn, jobs, args, script_path):
    """Return [fn(j) for j in jobs] (in order), computed by `args.workers` processes."""
    if args.merge:                                               # ---- merge-only mode
        return _merge(jobs, args.workers, args.parts_dir)
    if args.shard is not None:                                   # ---- worker mode
        part = [fn(j) for j in jobs[args.shard::args.nshards]]
        final = os.path.join(args.parts_dir, f"part_{args.shard}.pkl")
        with open(final + ".tmp", "wb") as f:
            pickle.dump(part, f)
        os.replace(final + ".tmp", final)                        # atomic: the file exists only if complete
        return None
    if args.workers <= 1:                                        # ---- serial
        return [fn(j) for j in jobs]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:                   # ---- launcher
        base = [sys.executable, script_path] + [a for a in sys.argv[1:]]
        procs = [subprocess.Popen(base + ["--shard", str(k), "--nshards", str(args.workers), "--parts-dir", tmp],
                                  env=env) for k in range(args.workers)]
        codes = [p.wait() for p in procs]
        parts = []
        for k in range(args.workers):
            path = os.path.join(tmp, f"part_{k}.pkl")
            if not os.path.exists(path):                         # a worker that never finished its jobs
                raise RuntimeError(f"worker {k} produced no result (exit codes: {codes})")
            with open(path, "rb") as f:
                parts.append(pickle.load(f))
        if any(codes):                                           # results are complete; report the odd exit code
            print(f"note: worker exit codes {codes} (results were written completely)", file=sys.stderr)
    return [parts[i % args.workers][i // args.workers] for i in range(len(jobs))]
