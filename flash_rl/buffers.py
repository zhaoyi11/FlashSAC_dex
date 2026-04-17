import io
import pathlib
import random
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, MutableMapping, Optional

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
# Keys stored per step in the per-env accumulation buffer. `next_observation`
# is omitted: within an episode next_obs[t] == obs[t+1], and the terminal
# next_obs is appended as an extra trailing row on the "observation" array.
STEP_KEYS = ("observation", "action", "reward", "terminated", "truncated")


def episode_len(episode: dict[str, np.ndarray]) -> int:
    # Use "reward" (length N) rather than the first key, since "observation"
    # has shape (N+1, ...) in our collapsed-next-obs layout.
    return int(episode["reward"].shape[0])


def _save_episode(episode: dict[str, np.ndarray], fn: pathlib.Path) -> None:
    with io.BytesIO() as bs:
        np.savez_compressed(bs, **episode)
        bs.seek(0)
        with fn.open("wb") as f:
            f.write(bs.read())


def _save_and_release(
    episode: dict[str, np.ndarray],
    fn: pathlib.Path,
    sem: "threading.BoundedSemaphore",
) -> None:
    try:
        _save_episode(episode, fn)
    finally:
        sem.release()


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

    Additionally maintains a small shared-memory ring buffer fed by an
    n-step deque so that DataLoader workers can sample from in-progress
    episode data with only n_step steps of latency.
    """

    def __init__(
        self,
        replay_dir: str,
        num_envs: int,
        observation_shape: tuple[int, ...] = (1,),
        action_shape: tuple[int, ...] = (1,),
        n_step: int = 3,
        gamma: float = 0.99,
        ring_capacity: int = 0,
        min_length: int = 100_000,
        max_in_flight_writes: int = 8,
    ) -> None:
        self._replay_dir = pathlib.Path(replay_dir).expanduser()
        self._replay_dir.mkdir(parents=True, exist_ok=True)
        self._num_envs = num_envs

        self._per_env_buffer: list[list[dict[str, np.ndarray]]] = [[] for _ in range(num_envs)]

        self._writer = ThreadPoolExecutor(max_workers=2)
        self._pending: list[Future[None]] = []
        # Backpressure: cap episodes in flight so that a burst of simultaneous
        # env resets (common in IsaacLab at fixed episode length) cannot queue
        # thousands of fully materialized episodes while two writer threads drain.
        self._write_sem = threading.BoundedSemaphore(max_in_flight_writes)

        self._n_step = n_step
        self._gamma = np.float32(gamma)
        self._min_length = min_length
        self._ring_capacity = int(ring_capacity)

        if self._ring_capacity > 0:
            # Shared-memory ring buffer for low-latency sampling of in-progress
            # data. torch.share_memory_() places tensors in /dev/shm so
            # DataLoader worker processes can read them without IPC copies.
            m = self._ring_capacity
            self._n_step_deque: deque[dict[str, np.ndarray]] = deque(maxlen=n_step)
            self._ring_obs = torch.empty((m, *observation_shape), dtype=torch.float32).share_memory_()
            self._ring_next_obs = torch.empty((m, *observation_shape), dtype=torch.float32).share_memory_()
            self._ring_action = torch.empty((m, *action_shape), dtype=torch.float32).share_memory_()
            self._ring_reward = torch.empty(m, dtype=torch.float32).share_memory_()
            self._ring_terminated = torch.empty(m, dtype=torch.float32).share_memory_()
            self._ring_truncated = torch.empty(m, dtype=torch.float32).share_memory_()
            # meta[0] = write index, meta[1] = valid count
            self._ring_meta = torch.zeros(2, dtype=torch.long).share_memory_()

        self._preload()

    def __len__(self) -> int:
        return self._num_transitions

    @property
    def replay_dir(self) -> pathlib.Path:
        return self._replay_dir

    @property
    def num_episodes(self) -> int:
        return self._num_episodes

    def get_shared_ring(self) -> Optional[dict[str, torch.Tensor]]:
        """Return references to the shared-memory ring buffer tensors, or
        None when the ring is disabled (ring_capacity=0)."""
        if self._ring_capacity == 0:
            return None
        return {
            "observation": self._ring_obs,
            "next_observation": self._ring_next_obs,
            "action": self._ring_action,
            "reward": self._ring_reward,
            "terminated": self._ring_terminated,
            "truncated": self._ring_truncated,
            "meta": self._ring_meta,
        }

    def can_sample(self) -> bool:
        ring_count = int(self._ring_meta[1].item()) if self._ring_capacity > 0 else 0
        return ring_count + self._num_transitions >= self._min_length

    # ------------------------------------------------------------------
    # n-step computation (identical to original TorchUniformBuffer logic)
    # ------------------------------------------------------------------

    def _compute_nstep(self) -> dict[str, np.ndarray]:
        oldest = self._n_step_deque[0]
        newest = self._n_step_deque[-1]

        n_reward = newest["reward"].astype(np.float32).copy()
        n_terminated = newest["terminated"].astype(np.float32).copy()
        n_truncated = newest["truncated"].astype(np.float32).copy()
        n_next_obs = newest["next_observation"].copy()

        for i in reversed(range(self._n_step - 1)):
            t = self._n_step_deque[i]
            done = (t["terminated"].astype(bool) | t["truncated"].astype(bool)).astype(np.float32)
            n_reward = t["reward"].astype(np.float32) + self._gamma * n_reward * (1.0 - done)
            mask = done.astype(bool)
            n_terminated[mask] = t["terminated"][mask].astype(np.float32)
            n_truncated[mask] = t["truncated"][mask].astype(np.float32)
            n_next_obs[mask] = t["next_observation"][mask]

        return {
            "observation": oldest["observation"],
            "action": oldest["action"],
            "reward": n_reward,
            "terminated": n_terminated,
            "truncated": n_truncated,
            "next_observation": n_next_obs,
        }

    def _write_ring(self, processed: dict[str, np.ndarray]) -> None:
        n = processed["observation"].shape[0]
        idx = int(self._ring_meta[0].item())
        end = idx + n
        if end <= self._ring_capacity:
            s = slice(idx, end)
        else:
            s = (torch.arange(n) + idx) % self._ring_capacity
        self._ring_obs[s] = torch.from_numpy(processed["observation"])
        self._ring_next_obs[s] = torch.from_numpy(processed["next_observation"])
        self._ring_action[s] = torch.from_numpy(processed["action"])
        self._ring_reward[s] = torch.from_numpy(processed["reward"])
        self._ring_terminated[s] = torch.from_numpy(processed["terminated"])
        self._ring_truncated[s] = torch.from_numpy(processed["truncated"])
        count = int(self._ring_meta[1].item())
        self._ring_meta[0] = (idx + n) % self._ring_capacity
        self._ring_meta[1] = min(count + n, self._ring_capacity)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, transition: MutableMapping[str, Any]) -> None:
        """Add a batched transition (num_envs, ...) and save completed episodes.

        Two parallel data paths from the same incoming batch:
          1. n-step deque -> shared ring buffer  (optional; immediate, for workers)
          2. per-env buffer -> episode extraction -> disk  (on episode done)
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

        # PATH 1: n-step deque -> shared ring buffer (only if ring enabled)
        if self._ring_capacity > 0:
            self._n_step_deque.append(batch)
            if len(self._n_step_deque) >= self._n_step:
                processed = self._compute_nstep()
                self._write_ring(processed)

        # PATH 2: per-env accumulation -> disk
        # Per step we store only STEP_KEYS (no next_observation); the terminal
        # next_observation is appended as an extra trailing row on the
        # "observation" array when the episode completes.
        done = batch["terminated"].astype(bool) | batch["truncated"].astype(bool)
        for i in range(self._num_envs):
            self._per_env_buffer[i].append({key: batch[key][i].copy() for key in STEP_KEYS})
            if done[i]:
                env_buf = self._per_env_buffer[i]
                obs_stack = np.stack([t["observation"] for t in env_buf])
                terminal = batch["next_observation"][i].copy()[None]
                episode = {
                    "observation": np.concatenate([obs_stack, terminal], axis=0),
                    "action": np.stack([t["action"] for t in env_buf]),
                    "reward": np.stack([t["reward"] for t in env_buf]),
                    "terminated": np.stack([t["terminated"] for t in env_buf]),
                    "truncated": np.stack([t["truncated"] for t in env_buf]),
                }
                self._per_env_buffer[i] = []
                self._store_episode(episode)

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
        # Backpressure on the add() caller: block here if too many episode
        # dicts are already sitting in the writer queue. Prevents a
        # synchronized-reset burst from materializing thousands of episodes.
        self._write_sem.acquire()
        fut = self._writer.submit(_save_and_release, episode, path, self._write_sem)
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
        shared_ring: Optional[dict[str, torch.Tensor]] = None,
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
        self._shared_ring = shared_ring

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
        episode["n_step_indices"] = indices.astype(np.int32)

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

    def _sample_from_ring(self, ring_count: int) -> dict[str, np.ndarray]:
        """Sample a single transition from the shared-memory ring buffer."""
        ring = self._shared_ring
        assert ring is not None
        cap = ring["observation"].shape[0]
        if ring_count >= cap:
            idx = np.random.randint(0, cap)
        else:
            write_idx = int(ring["meta"][0].item())
            idx = (write_idx - ring_count + np.random.randint(0, ring_count)) % cap
        return {
            "observation": ring["observation"][idx].numpy(),
            "action": ring["action"][idx].numpy(),
            "reward": ring["reward"][idx].numpy(),
            "terminated": ring["terminated"][idx].numpy(),
            "truncated": ring["truncated"][idx].numpy(),
            "next_observation": ring["next_observation"][idx].numpy(),
        }

    def _sample_from_episodes(self) -> dict[str, np.ndarray]:
        """Sample a single transition from disk-loaded episodes.

        Episodes store "observation" with shape (ep_len + 1, ...); the trailing
        row is the terminal next-obs.  next_observation is recovered by
        indexing `observation[nidx + 1]` where `nidx` is the clipped end of
        the n-step window.
        """
        _eps_fn, episode = self._sample_episode()
        idx = np.random.randint(0, episode_len(episode))
        nidx = int(episode["n_step_indices"][idx])
        return {
            "observation": episode["observation"][idx],
            "action": episode["action"][idx],
            "reward": episode["n_step_reward"][idx],
            "terminated": episode["n_step_terminated"][idx],
            "truncated": episode["n_step_truncated"][idx],
            "next_observation": episode["observation"][nidx + 1],
        }

    def _sample(self) -> dict[str, np.ndarray]:
        try:
            self._try_fetch()
        except Exception:
            traceback.print_exc()
        self._samples_since_last_fetch += 1

        ring_count = 0
        if self._shared_ring is not None:
            ring_count = int(self._shared_ring["meta"][1].item())

        # Wait until we have data from either pool.
        while not self._episode_fns and ring_count == 0:
            self._samples_since_last_fetch = self._fetch_every
            self._try_fetch()
            if self._shared_ring is not None:
                ring_count = int(self._shared_ring["meta"][1].item())
            if not self._episode_fns and ring_count == 0:
                time.sleep(0.1)

        # Proportional sampling: probability of each pool is proportional
        # to the number of valid transitions it holds, giving approximate
        # uniformity across all available data.
        disk_size = self._size
        total = disk_size + ring_count

        if total == 0:
            time.sleep(0.1)
            return self._sample()

        if ring_count > 0 and (disk_size == 0 or random.random() < ring_count / total):
            return self._sample_from_ring(ring_count)
        else:
            return self._sample_from_episodes()

    def __iter__(self):  # type: ignore[override]
        while True:
            yield self._sample()


def _worker_init_fn(worker_id: int) -> None:
    seed = np.random.get_state()[1][0] + worker_id
    np.random.seed(int(seed))
    random.seed(int(seed))


def _numpy_collate(batch: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Stack numpy arrays first, then convert to tensor once (avoids slow per-element conversion)."""
    keys = batch[0].keys()
    return {k: torch.from_numpy(np.stack([b[k] for b in batch])) for k in keys}


def make_replay_loader(
    replay_dir: str,
    max_size: int,
    batch_size: int,
    num_workers: int,
    n_step: int,
    gamma: float,
    fetch_every: int = 1000,
    save_snapshot: bool = True,
    shared_ring: Optional[dict[str, torch.Tensor]] = None,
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
        shared_ring=shared_ring,
    )

    loader = torch.utils.data.DataLoader(
        iterable,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        collate_fn=_numpy_collate,
    )
    return loader
