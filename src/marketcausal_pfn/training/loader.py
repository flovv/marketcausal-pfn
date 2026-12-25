"""Multi-worker prefetching SCM batch loader for CPU and GPU training."""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
import multiprocessing
from typing import Iterator

from marketcausal_pfn.scm_prior.config import PriorConfig
from marketcausal_pfn.scm_prior.generator import EpisodeBatch, SyntheticSCMGenerator


def _generate_batch_worker(cfg_dict: dict[str, object], batch_size: int, seed: int) -> EpisodeBatch:
    """Top-level picklable worker function generating one synthetic SCM batch."""
    cfg = PriorConfig(**cfg_dict)  # type: ignore[arg-type]
    gen = SyntheticSCMGenerator(cfg, seed=seed)
    return gen.sample_batch(batch_size)


class MultiWorkerBatchLoader:
    """Prefetches synthetic EpisodeBatch objects asynchronously via ProcessPoolExecutor.

    When `num_workers == 0`, falls back seamlessly to synchronous in-process generation
    (useful for tiny unit tests and debugging).
    """

    def __init__(
        self,
        batch_size: int,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        base_seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.num_workers = max(0, int(num_workers))
        self.prefetch = max(1, self.num_workers * max(1, int(prefetch_factor)))
        self.base_seed = base_seed
        self._executor: ProcessPoolExecutor | None = None
        if self.num_workers > 0:
            ctx = multiprocessing.get_context("spawn")
            self._executor = ProcessPoolExecutor(max_workers=self.num_workers, mp_context=ctx)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> MultiWorkerBatchLoader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def iter_batches(self, cfg_dicts: list[dict[str, object]]) -> Iterator[EpisodeBatch]:
        """Yield one EpisodeBatch per PriorConfig dict in `cfg_dicts`."""
        if self._executor is None:
            for i, cdict in enumerate(cfg_dicts):
                yield _generate_batch_worker(cdict, self.batch_size, self.base_seed + i)
            return

        pending: list[Future[EpisodeBatch]] = []
        submit_idx = 0
        total = len(cfg_dicts)

        while submit_idx < min(self.prefetch, total):
            pending.append(
                self._executor.submit(
                    _generate_batch_worker,
                    cfg_dicts[submit_idx],
                    self.batch_size,
                    self.base_seed + submit_idx,
                )
            )
            submit_idx += 1

        while pending:
            fut = pending.pop(0)
            batch = fut.result()
            if submit_idx < total:
                pending.append(
                    self._executor.submit(
                        _generate_batch_worker,
                        cfg_dicts[submit_idx],
                        self.batch_size,
                        self.base_seed + submit_idx,
                    )
                )
                submit_idx += 1
            yield batch
