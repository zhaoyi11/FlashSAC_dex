import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import argparse
from dataclasses import dataclass
from typing import MutableMapping

import numpy as np
import tyro

import flash_rl.config as config
import flash_rl.utils as utils
from flash_rl.agent import create_agent
from flash_rl.envs import make_isaaclab_env
from flash_rl.utils import Tensor


@dataclass
class PlayConfig:
    cfg: config.Config
    checkpoint_path: str
    num_envs: int = 16
    num_episodes: int = 10
    headless: bool = False

    def __post_init__(self) -> None:
        self.cfg.agent_cfg.buffer_max_length = 1


def play(play_cfg: PlayConfig) -> None:
    cfg = play_cfg.cfg
    checkpoint_path = play_cfg.checkpoint_path
    num_envs = play_cfg.num_envs
    num_episodes = play_cfg.num_episodes

    utils.seeding(cfg.seed)

    env = make_isaaclab_env(
        env_name=cfg.env_cfg.env_name,
        num_envs=num_envs,
        seed=cfg.seed,
        headless=play_cfg.headless,
    )

    _, env_info = env.reset(random_start_init=False)
    agent = create_agent(
        observation_space=env.observation_space,
        action_space=env.action_space,
        env_info=env_info,
        cfg=cfg.agent_cfg,
    )

    agent.load(checkpoint_path)

    observations, _ = env.reset(random_start_init=False)
    prev_transition: MutableMapping[str, Tensor] = {"next_observation": observations}
    completed_episodes = 0
    episode_returns = np.zeros(num_envs)

    while completed_episodes < num_episodes:
        actions = agent.sample_actions(interaction_step=0, prev_transition=prev_transition, training=False)
        actions = np.array(actions)
        next_observations, rewards, terminateds, truncateds, infos = env.step(actions)

        episode_returns += rewards
        episode_dones = np.logical_or(terminateds, truncateds)

        for idx in range(num_envs):
            if episode_dones[idx]:
                completed_episodes += 1
                print(f"Episode {completed_episodes}: return = {episode_returns[idx]:.2f}")
                episode_returns[idx] = 0.0
                if completed_episodes >= num_episodes:
                    break

        observations = next_observations
        prev_transition = {"next_observation": observations}

    env.close()


if __name__ == "__main__":
    play_cfg = tyro.cli(PlayConfig)
    play(play_cfg)
