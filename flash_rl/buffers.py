import datetime
import io
import pathlib
import random
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, MutableMapping

import numpy as np
import torch
from torch.utils.data import IterableDataset

from flash_rl.utils import NDArray, Tensor

_NP_TO_TORCH_DTYPE: dict[np.dtype[Any], torch.dtype] = {
    np.dtype(np.float64): torch.float32,
    np.dtype(np.float32): torch.float32,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.bool_): torch.bool,
    np.dtype(np.uint8): torch.uint8,
}


def _numpy_dtype_to_torch(dtype: Any) -> torch.dtype:
    """Convert a numpy dtype to a torch dtype, enforcing float32 for float64."""
    dtype = np.dtype(dtype)
    if dtype in _NP_TO_TORCH_DTYPE:
        return _NP_TO_TORCH_DTYPE[dtype]
    return torch.float32


Batch = MutableMapping[str, Tensor]

DATA_KEYS = ("observation", "action", "reward", "terminated", "truncated", "next_observation")


def episode_len(episode: dict[str, np.ndarray]) -> int:
    return next(iter(episode.values())).shape[0]


def _save_episode(episode: dict[str, np.ndarray], fn: pathlib.Path) -> None:
    with io.BytesIO() as bs:
        np.savez(bs, **episode)
        bs.seek(0)
        with fn.open("wb") as f:
            f.write(bs.read())


def _load_episode(fn: pathlib.Path) -> dict[str, np.ndarray]:
    with fn.open("rb") as f:
        episode = np.load(f)
        return {k: episode[k] for k in episode.keys()}


def _episode_path(replay_dir: pathlib.Path, eps_idx: int) -> pathlib.Path:
    """Deterministic O(1)-discoverable filename: 0000000042.npz"""
    return replay_dir / f"{eps_idx:010d}.npz"


class ReplayBufferStorage:
    """Episode-based replay buffer storage for vectorized environments.

    Accumulates transitions in a compact batch buffer and saves completed
    episodes as .npz files to disk asynchronously.  Files are named by
    sequential integer index so DataLoader workers can discover new
    episodes via O(1) stat() probes instead of O(N) directory scans.
    """

    def __init__(self, replay_dir: str, num_envs: int) -> None:
        self._replay_dir = pathlib.Path(replay_dir).expanduser()
        self._replay_dir.mkdir(parents=True, exist_ok=True)
        self._num_envs = num_envs

        self._batch_buffer: list[dict[str, np.ndarray]] = []
        self._episode_starts = np.zeros(num_envs, dtype=np.int64)
        self._base_idx = 0
        self._step_idx = 0

        self._writer = ThreadPoolExecutor(max_workers=2)
        self._pending: list[Future[None]] = []

        self._preload()

    def __len__(self) -> int:
        return self._num_transitions

    @property
    def replay_dir(self) -> pathlib.Path:
        return self._replay_dir

    @property
    def num_episodes(self) -> int:
        return self._num_episodes

    def add(self, transition: MutableMapping[str, Any]) -> None:
        """Add a batched transition (num_envs, ...) and save completed episodes.

        Batch-converts data once per key (6 ops) instead of per-env (6*num_envs).
        Only iterates over done envs for episode extraction.
        """
        batch: dict[str, np.ndarray] = {}
        for key in DATA_KEYS:
            v = transition[key]
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu().numpy()
            v = np.asarray(v)
            if np.issubdtype(v.dtype, np.floating):
                batch[key] = v.astype(np.float32, copy=False)
            else:
                batch[key] = v

        self._batch_buffer.append(batch)
        self._step_idx += 1

        done = batch["terminated"].astype(bool) | batch["truncated"].astype(bool)
        done_indices = np.nonzero(done)[0]

        for env_idx in done_indices:
            env_idx_int = int(env_idx)
            abs_start = int(self._episode_starts[env_idx_int])
            buf_start = abs_start - self._base_idx
            buf_end = self._step_idx - self._base_idx

            episode = {
                key: np.stack(
                    [self._batch_buffer[t][key][env_idx_int] for t in range(buf_start, buf_end)]
                )
                for key in DATA_KEYS
            }
            self._episode_starts[env_idx_int] = self._step_idx
            self._store_episode(episode)

        min_start = int(self._episode_starts.min())
        if min_start > self._base_idx:
            trim = min_start - self._base_idx
            del self._batch_buffer[:trim]
            self._base_idx = min_start

    def _preload(self) -> None:
        self._num_episodes = 0
        self._num_transitions = 0
        while _episode_path(self._replay_dir, self._num_episodes).exists():
            ep = _load_episode(_episode_path(self._replay_dir, self._num_episodes))
            self._num_transitions += episode_len(ep)
            self._num_episodes += 1

    def _store_episode(self, episode: dict[str, np.ndarray]) -> None:
        eps_idx = self._num_episodes
        eps_len = episode_len(episode)
        self._num_episodes += 1
        self._num_transitions += eps_len
        path = _episode_path(self._replay_dir, eps_idx)
        fut = self._writer.submit(_save_episode, episode, path)
        self._pending.append(fut)
        if len(self._pending) > 64:
            self._pending = [f for f in self._pending if not f.done()]

    def close(self) -> None:
        self._writer.shutdown(wait=True)


class ReplayBuffer(IterableDataset):
    """Episode-based replay buffer that loads episodes from disk and samples
    individual transitions with pre-computed n-step returns.

    Workers discover new episodes by probing sequential integer filenames
    (O(1) per probe) instead of scanning the entire directory (O(N)).
    """

    def __init__(
        self,
        replay_dir: str | pathlib.Path,
        max_size: int,
        num_workers: int,
        n_step: int,
        gamma: float,
        fetch_every: int,
        save_snapshot: bool = True,
    ) -> None:
        self._replay_dir = pathlib.Path(replay_dir).expanduser()
        self._size = 0
        self._max_size = max_size
        self._num_workers = max(1, num_workers)
        self._episode_fns: list[pathlib.Path] = []
        self._episodes: dict[pathlib.Path, dict[str, np.ndarray]] = {}
        self._ep_weights: list[float] = []
        self._cum_weights: list[float] = []
        self._cum_weights_dirty = True
        self._n_step = n_step
        self._gamma = gamma
        self._fetch_every = fetch_every
        self._samples_since_last_fetch = fetch_every
        self._save_snapshot = save_snapshot
        self._next_fetch_idx = 0

    def _precompute_nstep(self, episode: dict[str, np.ndarray]) -> None:
        """Vectorized n-step return pre-computation for the entire episode.

        Done once per episode load; amortised across all future samples.
        In episode-based storage, done only occurs at the terminal step,
        so the discounted sum has no intermediate truncation.
        """
        ep_len = episode_len(episode)
        n = self._n_step
        gamma = np.float32(self._gamma)

        rewards = episode["reward"].astype(np.float32)
        n_rewards = np.zeros(ep_len, dtype=np.float32)
        for i in range(n):
            end = ep_len - i
            if end <= 0:
                break
            n_rewards[:end] += (gamma ** np.float32(i)) * rewards[i : i + end]

        indices = np.minimum(np.arange(ep_len) + n - 1, ep_len - 1)

        episode["n_step_reward"] = n_rewards
        episode["n_step_terminated"] = episode["terminated"][indices].astype(np.float32)
        episode["n_step_truncated"] = episode["truncated"][indices].astype(np.float32)
        episode["n_step_next_observation"] = episode["next_observation"][indices]

    def _sample_episode(self) -> tuple[pathlib.Path, dict[str, np.ndarray]]:
        if self._cum_weights_dirty:
            self._cum_weights = list(np.cumsum(self._ep_weights).astype(float))
            self._cum_weights_dirty = False
        eps_fn = random.choices(self._episode_fns, cum_weights=self._cum_weights, k=1)[0]
        return eps_fn, self._episodes[eps_fn]

    def _store_episode(self, eps_fn: pathlib.Path) -> bool:
        try:
            ep = _load_episode(eps_fn)
        except Exception:
            return False
        self._precompute_nstep(ep)
        eps_len = episode_len(ep)
        while eps_len + self._size > self._max_size:
            if not self._episode_fns:
                break
            early_eps_fn = self._episode_fns.pop(0)
            early_eps = self._episodes.pop(early_eps_fn)
            self._size -= episode_len(early_eps)
            self._ep_weights.pop(0)
            if not self._save_snapshot:
                early_eps_fn.unlink(missing_ok=True)
        self._episode_fns.append(eps_fn)
        self._episodes[eps_fn] = ep
        self._size += eps_len
        self._ep_weights.append(float(eps_len))
        self._cum_weights_dirty = True
        return True

    def _try_fetch(self) -> None:
        """Discover new episodes via sequential O(1) file probes.

        Instead of scanning the entire directory (O(N) where N grows forever),
        we probe deterministic filenames {idx:010d}.npz starting from the last
        known index.  Each probe is a single stat() syscall.

        Only advances _next_fetch_idx when a file is actually found, so we
        never skip past episodes that haven't been written yet by the async
        writer.
        """
        if self._samples_since_last_fetch < self._fetch_every:
            return
        self._samples_since_last_fetch = 0
        try:
            worker_id = torch.utils.data.get_worker_info().id  # type: ignore[union-attr]
        except Exception:
            worker_id = 0

        probe_idx = self._next_fetch_idx
        consecutive_misses = 0
        while consecutive_misses < 20:
            if probe_idx % self._num_workers != worker_id:
                probe_idx += 1
                continue

            fn = _episode_path(self._replay_dir, probe_idx)
            if fn.exists():
                if fn not in self._episodes:
                    if not self._store_episode(fn):
                        probe_idx += 1
                        continue
                self._next_fetch_idx = probe_idx + 1
                consecutive_misses = 0
            else:
                consecutive_misses += 1
            probe_idx += 1

    def _sample(self) -> dict[str, np.ndarray]:
        try:
            self._try_fetch()
        except Exception:
            traceback.print_exc()
        self._samples_since_last_fetch += 1

        while not self._episode_fns:
            self._samples_since_last_fetch = self._fetch_every
            self._try_fetch()
            if not self._episode_fns:
                time.sleep(0.1)

        _eps_fn, episode = self._sample_episode()
        idx = np.random.randint(0, episode_len(episode))

        return {
            "observation": episode["observation"][idx],
            "action": episode["action"][idx],
            "reward": episode["n_step_reward"][idx],
            "terminated": episode["n_step_terminated"][idx],
            "truncated": episode["n_step_truncated"][idx],
            "next_observation": episode["n_step_next_observation"][idx],
        }

    def __iter__(self):  # type: ignore[override]
        while True:
            yield self._sample()


def _worker_init_fn(worker_id: int) -> None:
    seed = np.random.get_state()[1][0] + worker_id
    np.random.seed(int(seed))
    random.seed(int(seed))


def make_replay_loader(
    replay_dir: str,
    max_size: int,
    batch_size: int,
    num_workers: int,
    n_step: int,
    gamma: float,
    fetch_every: int = 1000,
    save_snapshot: bool = True,
) -> torch.utils.data.DataLoader:
    max_size_per_worker = max_size // max(1, num_workers)

    iterable = ReplayBuffer(
        replay_dir=replay_dir,
        max_size=max_size_per_worker,
        num_workers=num_workers,
        n_step=n_step,
        gamma=gamma,
        fetch_every=fetch_every,
        save_snapshot=save_snapshot,
    )

    loader = torch.utils.data.DataLoader(
        iterable,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
    )
    return loader
