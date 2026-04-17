from typing import Any, Union, Optional, Callable
import random
import numpy as np
import numpy.typing as npt
import torch

## type aliases
NDArray = npt.NDArray[Any]
F32NDArray = npt.NDArray[np.float32]
Tensor = Union[NDArray, torch.Tensor]


## logger
class AverageMeter:
    """
    Tracks and calculates the average and current values of a series of numbers.
    """

    def __init__(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        # TODO: description for using n
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __format__(self, format: str) -> str:
        return "{self.val:{format}} ({self.avg:{format}})".format(self=self, format=format)


class AverageMeterDict:
    """
    Manages a collection of AverageMeter instances,
    allowing for grouped tracking and averaging of multiple metrics.
    """

    def __init__(self, meters: Optional[dict[str, AverageMeter]] = None):
        self.meters = meters if meters else {}

    def __getitem__(self, key: str) -> AverageMeter:
        if key not in self.meters:
            meter = AverageMeter()
            meter.update(0)
            return meter
        return self.meters[key]

    def update(self, name: str, value: float, n: int = 1) -> None:
        if name not in self.meters:
            self.meters[name] = AverageMeter()
        self.meters[name].update(value, n)

    def reset(self) -> None:
        for meter in self.meters.values():
            meter.reset()

    def values(self, format_string: str = "{}") -> dict[str, float]:
        return {format_string.format(name): meter.val for name, meter in self.meters.items()}

    def averages(self, format_string: str = "{}") -> dict[str, float]:
        return {format_string.format(name): meter.avg for name, meter in self.meters.items()}

from typing import Any, Optional

import numpy as np
from omegaconf import OmegaConf


class WandbTrainerLogger:
    def __init__(self, cfg: Any):
        import wandb

        self._wandb = wandb
        self.cfg = cfg
        wandb.init(
            project=cfg.project_name,
            entity=cfg.entity_name,
            group=cfg.group_name,
            config=cfg,  # type: ignore
        )
        self.media_dict: dict[str, Any] = {}
        self.reset()

    def update_metric(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if isinstance(v, (float, int)):
                self.average_meter_dict.update(k, v)
            elif isinstance(v, np.ndarray) and v.ndim == 5:
                self.media_dict[k] = self._wandb.Video(v, fps=30, format="gif")
            else:
                self.media_dict[k] = v

    def log_metric(self, step: int) -> None:
        log_data = {}
        log_data.update(self.average_meter_dict.averages())
        log_data.update(self.media_dict)
        self._wandb.log(log_data, step=step)

    def reset(self) -> None:
        self.average_meter_dict = AverageMeterDict()
        self.media_dict.clear()


class TensorboardTrainerLogger:
    def __init__(self, cfg: Any):
        from datetime import datetime

        from torch.utils.tensorboard import SummaryWriter

        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        log_dir = f"runs/{cfg.group_name}/{cfg.exp_name}/{cfg.env.env_name}_seed{cfg.seed}_{timestamp}"
        self.writer = SummaryWriter(log_dir=log_dir)  # type: ignore[no-untyped-call]
        self.writer.add_text("config", OmegaConf.to_yaml(cfg))  # type: ignore[no-untyped-call]
        self.media_dict: dict[str, Any] = {}
        self.reset()

    def update_metric(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if isinstance(v, (float, int)):
                self.average_meter_dict.update(k, v)
            else:
                self.media_dict[k] = v

    def log_metric(self, step: int) -> None:
        for k, v in self.average_meter_dict.averages().items():
            self.writer.add_scalar(k, v, global_step=step)  # type: ignore[no-untyped-call]
        for k, v in self.media_dict.items():
            if isinstance(v, np.ndarray) and v.ndim == 5:
                # v: (B, T, C, H, W) uint8 — encode to animated gif, bypassing moviepy
                import io

                from PIL import Image
                from tensorboard.compat.proto.summary_pb2 import Summary

                frames = v[0].transpose(0, 2, 3, 1)  # (T, H, W, C)
                frames_pil = [Image.fromarray(f) for f in frames]
                buf = io.BytesIO()
                frames_pil[0].save(
                    buf,
                    format="GIF",
                    save_all=True,
                    append_images=frames_pil[1:],
                    duration=33,
                    loop=0,
                )
                _, h, w, _ = frames.shape
                image_summary = Summary.Image(encoded_image_string=buf.getvalue(), height=h, width=w)
                summary = Summary(value=[Summary.Value(tag=k, image=image_summary)])
                assert self.writer.file_writer is not None
                self.writer.file_writer.add_summary(summary, global_step=step)
        self.writer.flush()  # type: ignore[no-untyped-call]

    def reset(self) -> None:
        self.average_meter_dict = AverageMeterDict()
        self.media_dict.clear()



# math
import math

import torch
import torch.nn.functional as F


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """
    Safe version of TanhTransform that clips values to prevent numerical issues.
    https://github.com/google-deepmind/distrax/issues/216
    """
    # log(1 - tanh^2(x)) = log(4) - 2*log(exp(x) + exp(-x))
    #                    = 2*(log(2) - x - softplus(-2x))
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


## scheduler 
def warmup_cosine_decay_scheduler(
    init_value: float,
    peak_value: float,
    end_value: float,
    warmup_steps: int,
    decay_steps: int,
) -> Callable[[int], float]:
    def scheduler(step: int) -> float:
        if step < warmup_steps:
            # Warmup phase: linear interpolation from init to peak
            return init_value + (peak_value - init_value) * (step / warmup_steps)
        # NOTE: uses optax style (`decay_steps` = total schedule length)
        # https://github.com/google-deepmind/optax/blob/main/optax/schedules/_schedule.py#L652
        elif step < decay_steps:
            # Cosine decay phase
            decay_step = step - warmup_steps
            progress = decay_step / (decay_steps - warmup_steps)
            # Cosine decay from peak to end
            return end_value + (peak_value - end_value) * 0.5 * (1 + math.cos(math.pi * progress))
        else:
            return end_value

    return scheduler

## reward normalization

import os
from typing import TypeVar

import torch

Config = TypeVar("Config")


@torch.compile
def _update_reward_stats(
    reward: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    G_r: torch.Tensor,
    G_r_max: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    done = torch.logical_or(terminated, truncated).float()
    new_G_r = gamma * (1.0 - done) * G_r + reward
    new_G_r_max = torch.maximum(G_r_max, torch.max(torch.abs(new_G_r)))
    return new_G_r, new_G_r_max


@torch.compile
def _scale_reward(
    rewards: torch.Tensor,
    G_var: torch.Tensor,
    G_r_max: torch.Tensor,
    G_max: float,
    eps: float,
) -> torch.Tensor:
    var_denominator = torch.sqrt(G_var + eps)
    min_required_denominator = G_r_max / G_max
    denominator = torch.maximum(var_denominator, min_required_denominator)
    return rewards / denominator


@torch.compile
def _update_mean_var_count_from_moments(
    samples: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    running_count: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Updates the mean, var and count using the previous mean, var, count and batch values."""
    sample_mean = torch.mean(samples, dim=0)
    sample_var = torch.var(samples, dim=0, unbiased=False)
    sample_count = float(samples.shape[0])

    delta = sample_mean - running_mean
    total_count = running_count + sample_count
    ratio = sample_count / total_count

    new_mean = running_mean + delta * ratio
    m_a = running_var * (running_count + epsilon)
    m_b = sample_var * sample_count
    M2 = m_a + m_b + torch.square(delta) * running_count * ratio
    new_var = M2 / total_count

    return (
        new_mean,
        new_var,
        total_count,
    )


class RewardNormalizer:
    """
    Normalize rewards using the variance of a running estimate of the discounted returns.
    In policy gradient methods, the update rule often involves the term ∇log π(a|s)⋅G_t, where G_t is the return
    from time t. Scaling G_t to have unit variance can be an effective variance reduction technique.

    Note: Return statistics is updated only on sample_actions with training == True
    """

    def __init__(
        self,
        gamma: float,
        G_max: float,
        load_rms: bool,
        device: torch.device,
        epsilon: float = 1e-8,
    ):
        self.gamma = gamma
        # running estimates of the discounted return
        self.G_r = torch.zeros(1, dtype=torch.float32, device=device)  # Lazy init to num_envs
        self.G_r_max = torch.zeros(1, dtype=torch.float32, device=device)
        self.G_rms = RunningMeanStd(
            shape=(1,),
            device=device,
            dtype=torch.float32,
        )
        self.G_max = G_max
        self.load_rms = load_rms
        self.epsilon = epsilon
        self.device = device

    def update_reward_stats(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        self.G_r, self.G_r_max = _update_reward_stats(
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            G_r=self.G_r,
            G_r_max=self.G_r_max,
            gamma=self.gamma,
        )
        self.G_rms.update(self.G_r)

    def normalize_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
        normalized_rewards = _scale_reward(
            rewards=rewards,
            G_var=self.G_rms.var,
            G_r_max=self.G_r_max,
            G_max=self.G_max,
            eps=self.epsilon,
        )
        return normalized_rewards

    def save(self, path: str) -> None:
        """Save reward normalizer state.
        args:
            path (str): The full file path (e.g. "checkpoints/reward_normalizer.pt").
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "G_r": self.G_r,
            "G_r_max": self.G_r_max,
            "G_rms_mean": self.G_rms.mean,
            "G_rms_var": self.G_rms.var,
            "G_rms_count": self.G_rms.count,
        }
        torch.save(state, path)

    def load(self, path: str) -> None:
        """Load reward normalizer state.
        args:
            path (str): The full file path (e.g. "checkpoints/reward_normalizer.pt").
        """
        state = torch.load(path, map_location=self.device)
        self.G_r = state["G_r"]
        self.G_r_max = state["G_r_max"]
        self.G_rms.mean = state["G_rms_mean"]
        self.G_rms.var = state["G_rms_var"]
        self.G_rms.count = state["G_rms_count"]


class RunningMeanStd:
    """
    Tracks the mean, variance and count of values.
    https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
    """

    def __init__(
        self,
        device: torch.device,
        epsilon: float = 1e-4,
        shape: tuple[int, ...] = (),
        dtype: torch.dtype = torch.float32,
    ):
        """Tracks the mean, variance and count of values."""
        self.mean = torch.zeros(shape, dtype=dtype, device=device)
        self.var = torch.ones(shape, dtype=dtype, device=device)
        self.count = torch.tensor(0.0, dtype=dtype, device=device)
        self.epsilon = epsilon
        self.device = device

    def update(self, x: torch.Tensor) -> None:
        """Updates the mean, var and count from a batch of samples."""
        self.mean, self.var, self.count = _update_mean_var_count_from_moments(
            samples=x,
            running_mean=self.mean,
            running_var=self.var,
            running_count=self.count,
            epsilon=self.epsilon,
        )


def add_prefix_to_keys(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}/{k}": v for k, v in d.items()}


def seeding(seed: int) -> None:
    # Seeding
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def resolve_compile_mode(mode: str) -> str:
    """Resolve 'auto' compile mode based on the installed torch version."""
    if mode != "auto":
        return mode
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 9):
        # `max-autotune` turns on Inductor CUDA graphs; those can hit cudagraph-tree
        # pool accounting bugs on AOT backward + AMP. Prefer autotuning without graphs.
        return "max-autotune-no-cudagraphs"
    return "reduce-overhead"
