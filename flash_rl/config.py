import os
from dataclasses import dataclass, field
from typing import Any, Optional, Literal
from datetime import datetime


# @dataclass
# class LoggerConfig:
#     logger_type: str = "tensorboard"
#     save_path: str = "models/{group_name}/{exp_name}/{env_name}/seed{seed}-TIMESTAMP"
#     agent_load_path: Optional[str] = None
#     buffer_load_path: Optional[str] = None


@dataclass
class EnvConfig:
    env_type: str = "isaaclab"
    env_name: str = "Isaac-Repose-Cube-Allegro-Direct-v0"
    seed: int = 0
    num_train_envs: int = 1024
    num_eval_envs: Optional[int] = None
    num_record_envs: Optional[int] = None
    rescale_action: Optional[float] = None
    max_episode_steps: Optional[int] = None

    # num_env_steps: int = 50_000_896
    # num_eval_episodes: int = 1024
    # num_record_episodes: Optional[int] = None



@dataclass
class AgentConfig:
    seed: int = 0
    normalize_reward: bool = True
    normalized_G_max: float = 5.0

    asymmetric_observation: bool = False
    device_type: str = "cuda"

    buffer_max_length: int = 10_000_000
    buffer_min_length: int = 100_000
    buffer_device_type: str = "cuda"
    sample_batch_size: int = 2048

    replay_dir: str = "replay_buffer"
    num_replay_workers: int = 8
    fetch_every: int = 1000
    num_envs: int = 1024
    ring_capacity: int = 204_800

    learning_rate_init: float = 3e-4
    learning_rate_peak: float = 3e-4
    learning_rate_end: float = 1.5e-4
    learning_rate_warmup_rate: float = 1e-6
    learning_rate_warmup_step: Optional[int] = 0
    learning_rate_decay_rate: float = 1.0
    learning_rate_decay_step: Optional[int] = 97658

    actor_num_blocks: int = 2
    actor_hidden_dim: int = 128
    actor_bc_alpha: float = 0.0
    actor_noise_zeta_mu: float = 2.0
    actor_noise_zeta_max: int = 16
    actor_update_period: int = 2

    critic_num_blocks: int = 2
    critic_hidden_dim: int = 256
    critic_num_bins: int = 101
    critic_min_v: Optional[float] = None
    critic_max_v: Optional[float] = None
    critic_target_update_tau: float = 0.01

    temp_initial_value: float = 0.01
    temp_target_sigma: float = 0.15
    temp_target_entropy: Optional[float] = None

    gamma: float = 0.99
    n_step: int = 3

    use_compile: bool = True
    compile_mode: str = "auto"
    use_amp: bool = True

    load_optimizer: bool = True
    load_reward_normalizer: bool = True

    def __post_init__(self) -> None:
        if self.critic_min_v is None:
            self.critic_min_v = -self.normalized_G_max
        if self.critic_max_v is None:
            self.critic_max_v = self.normalized_G_max


@dataclass
class RunnerConfig:
    trainer_type: str = "trainer"
    updates_per_interaction_step: int = 2

    num_env_steps: int = 50_000_896

    evaluation_per_interaction_step: Optional[int] = None
    metrics_per_interaction_step: Optional[int] = None
    recording_per_interaction_step: Optional[int] = None
    logging_per_interaction_step: Optional[int] = None
    save_checkpoint_per_interaction_step: Optional[int] = None
    save_buffer_per_interaction_step: Optional[int] = None

    trainer_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    # wandb logger
    project_name: str = "FlashRL"
    entity_name: str = "aria-ic"
    group_name: str = "test"
    exp_name: str = "test"

    seed: int = 0
    mode: Literal["train", "eval"] = "train"

    num_env_steps: int = 50_000_896
    num_eval_episodes: int = 1024
    num_record_episodes: Optional[int] = 0

    save_path: str = "???"
    # logger_cfg: LoggerConfig = field(default_factory=LoggerConfig)
    env_cfg: EnvConfig = field(default_factory=EnvConfig)
    agent_cfg: AgentConfig = field(default_factory=AgentConfig)
    runner_cfg: RunnerConfig = field(default_factory=RunnerConfig)

    @property
    def num_interaction_steps(self) -> int:
        return self.num_env_steps // self.env_cfg.num_train_envs

    @property
    def num_update_steps(self) -> int:
        return self.num_interaction_steps * self.runner_cfg.updates_per_interaction_step

    def __post_init__(self) -> None:
        self.env_cfg.seed = self.seed
        self.agent_cfg.seed = self.seed
        self.agent_cfg.gamma = self.agent_cfg.gamma
        self.agent_cfg.n_step = self.agent_cfg.n_step
        self.agent_cfg.num_envs = self.env_cfg.num_train_envs

        timestamp = datetime.now().strftime("%m%d-%H%M%S")
        self.save_path = f"models/{self.group_name}/{self.exp_name}/{self.env_cfg.env_name}/seed{self.seed}-{timestamp}"
        self.agent_cfg.replay_dir = os.path.join(self.save_path, self.agent_cfg.replay_dir)

        num_update_steps = self.num_update_steps
        if self.agent_cfg.learning_rate_warmup_step is None:
            self.agent_cfg.learning_rate_warmup_step = int(
                self.agent_cfg.learning_rate_warmup_rate * num_update_steps
            )
        if self.agent_cfg.learning_rate_decay_step is None:
            self.agent_cfg.learning_rate_decay_step = int(
                self.agent_cfg.learning_rate_decay_rate * num_update_steps
            )

        rc = self.runner_cfg
        num_interaction_steps = self.num_interaction_steps
        if rc.evaluation_per_interaction_step is None:
            rc.evaluation_per_interaction_step = num_interaction_steps // 10
        if rc.metrics_per_interaction_step is None:
            rc.metrics_per_interaction_step = num_interaction_steps // 10
        if rc.recording_per_interaction_step is None:
            rc.recording_per_interaction_step = num_interaction_steps
        if rc.logging_per_interaction_step is None:
            rc.logging_per_interaction_step = num_interaction_steps // 100
        if rc.save_checkpoint_per_interaction_step is None:
            rc.save_checkpoint_per_interaction_step = num_interaction_steps


experiment_configs = {
    "dev": (
        "Test experiment.",
        Config(
            mode="train",
        ),
    ),
    "train": (
        "Train experiment.",
        Config(
            mode="train",
        ),
    ),
    "eval": (
        "Eval experiment.",
        Config(
            mode="eval",
            
        ),
    ),
}
