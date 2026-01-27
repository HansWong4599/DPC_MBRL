# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
from typing import Optional, Sequence, cast

import gymnasium as gym
import hydra.utils
import numpy as np
import omegaconf
import torch

import mbrl.constants
import mbrl.models
import mbrl.planning
import mbrl.third_party.pytorch_sac_pranz24 as pytorch_sac_pranz24
import mbrl.types
import mbrl.util
import mbrl.util.common
import mbrl.util.math
from mbrl.planning.sac_wrapper import SACAgent
from mbrl.third_party.pytorch_sac import VideoRecorder
from omegaconf import OmegaConf
import colorednoise as cn
import torch.nn.functional as F


MBPO_LOG_FORMAT = [
    ("env_step", "S", "int"),
    ("episode_reward", "R", "float"),
    ("episode_reward_std", "Rstd", "float"),
    ("epoch", "E", "int"),
    ("rollout_length", "RL", "int"),
]

MODEL_EVAL_LOG_FORMAT = [
    ("env_step", "S", "int"),
    ("horizon", "H", "int"),
    ("avg_obs_mse", "MSE", "float"),
    ("std_obs_mse", "STD", "float"),
    ("min_obs_mse", "MIN", "float"),
    ("max_obs_mse", "MAX", "float"),
    ("avg_reward_mse", "RMSE", "float"),
    ("std_reward_mse", "RSTD", "float"),
    ("min_reward_mse", "RMIN", "float"),
    ("max_reward_mse", "RMAX", "float"),
]


def rollout_model_and_populate_sac_buffer(
        model_env: mbrl.models.ModelEnv,
        replay_buffer: mbrl.util.ReplayBuffer,
        agent: SACAgent,
        sac_buffer: mbrl.util.ReplayBuffer,
        sac_samples_action: bool,
        rollout_horizon: int,
        batch_size: int,
        env_steps,
        env: gym.Env = None,
        logger: mbrl.util.Logger = None):
    batch = replay_buffer.sample(batch_size)
    initial_obs, *_ = cast(mbrl.types.TransitionBatch, batch).astuple()
    model_state = model_env.reset(
        initial_obs_batch=cast(np.ndarray, initial_obs),
        return_as_np=True,
    )
    accum_terminated = np.zeros(initial_obs.shape[0], dtype=bool)
    pred_truncated= np.zeros(initial_obs.shape[0], dtype=bool) # Let it be false all the time because model predictions do no get truncated
    obs = initial_obs
    num_added = 0
    for i in range(rollout_horizon):
        action = agent.act(obs, sample=sac_samples_action, batched=True)
        pred_next_obs, pred_rewards, pred_terminated, model_state = model_env.step(
            action, model_state, sample=True
        )
        if env is not None:
            # 生成49条轨迹（49是7的倍数），根据env_steps动态调整horizon
            num_trajectories = 490  # 49 % 7 = 0

            # 根据env_steps动态设置horizon
            if env_steps <= 10000:
                horizon = 1
            elif env_steps <= 100000:
                horizon = 5
            elif env_steps <= 200000:
                horizon = 10
            elif env_steps <= 300000:
                horizon = 15
            else:
                horizon = 20  # 默认最大horizon

            print(f"Step {env_steps}: Generating {num_trajectories} trajectories with horizon {horizon}...")

            # 生成真实轨迹数据
            true_observations = []  # [num_trajectories, horizon, obs_dim]
            true_next_observations = []  # [num_trajectories, horizon, obs_dim]
            true_rewards = []  # [num_trajectories, horizon]
            true_actions = []  # [num_trajectories, horizon, action_dim]

            for traj_idx in range(num_trajectories):
                # 重置环境，获取初始状态
                env_obs, _ = env.reset()
                traj_obs = []
                traj_next_obs = []
                traj_rewards = []
                traj_actions = []

                # 生成horizon步轨迹
                for step in range(horizon):
                    # 随机动作
                    env_action = env.action_space.sample()

                    # 执行动作
                    next_obs, reward, terminated, truncated, _ = env.step(env_action)

                    # 收集数据
                    traj_obs.append(env_obs.copy())
                    traj_next_obs.append(next_obs.copy())
                    traj_rewards.append(reward)
                    traj_actions.append(env_action.copy())

                    # 更新状态
                    env_obs = next_obs

                    # 如果终止，继续执行（用新状态）
                    if terminated or truncated:
                        env_obs, _ = env.reset()

                # 存储这条轨迹
                true_observations.append(traj_obs)
                true_next_observations.append(traj_next_obs)
                true_rewards.append(traj_rewards)
                true_actions.append(traj_actions)

            # 转换为numpy数组
            true_observations = np.array(true_observations)  # [49, horizon, obs_dim]
            true_next_observations = np.array(true_next_observations)  # [49, horizon, obs_dim]
            true_rewards = np.array(true_rewards)  # [49, horizon]
            true_actions = np.array(true_actions)  # [49, horizon, action_dim]

            # 生成模型预测轨迹 - 批量处理（评估用，避免与外层变量同名）
            eval_pred_next_observations = []  # [num_trajectories, horizon, obs_dim]
            eval_pred_rewards = []  # [num_trajectories, horizon]
            eval_pred_terminated = []  # [num_trajectories, horizon]

            # 对每个时间步进行批量预测
            for step in range(horizon):
                # 获取当前步的所有轨迹数据
                current_obs = true_observations[:, step, :]  # [49, obs_dim]
                current_actions = true_actions[:, step, :]  # [49, action_dim]

                # 重置模型环境（使用当前步的观测）
                eval_model_state = model_env.reset(initial_obs_batch=current_obs)

                # 批量预测
                eval_step_pred_next_obs, eval_step_pred_reward, eval_step_pred_term, eval_model_state = model_env.step(
                    current_actions, eval_model_state, sample=True
                )

                # 存储预测结果
                eval_pred_next_observations.append(eval_step_pred_next_obs)
                eval_pred_rewards.append(eval_step_pred_reward)
                eval_pred_terminated.append(eval_step_pred_term)

            # 转换为numpy数组
            eval_pred_next_observations = np.array(eval_pred_next_observations)  # [horizon, 49, obs_dim]
            eval_pred_rewards = np.array(eval_pred_rewards)  # [horizon, 49, 1] 或 [horizon, 49]
            eval_pred_terminated = np.array(eval_pred_terminated)  # [horizon, 49, 1] 或 [horizon, 49]
            if eval_pred_rewards.ndim == 3 and eval_pred_rewards.shape[2] == 1:
                eval_pred_rewards = eval_pred_rewards.squeeze(2)

            # 调试信息
            # print(f"pred_next_observations shape: {eval_pred_next_observations.shape}")
            # print(f"pred_rewards shape: {eval_pred_rewards.shape}")
            # print(f"pred_terminated shape: {eval_pred_terminated.shape}")
            #
            # # 处理可能的额外维度
            # if eval_pred_rewards.ndim == 3 and eval_pred_rewards.shape[2] == 1:
            #     eval_pred_rewards = eval_pred_rewards.squeeze(2)  # [horizon, 49]
            # if eval_pred_terminated.ndim == 3 and eval_pred_terminated.shape[2] == 1:
            #     eval_pred_terminated = eval_pred_terminated.squeeze(2)  # [horizon, 49]

            # 转置为 [49, horizon, obs_dim] 格式
            eval_pred_next_observations = eval_pred_next_observations.transpose(1, 0, 2)  # [49, horizon, obs_dim]
            eval_pred_rewards = eval_pred_rewards.transpose(1, 0)  # [49, horizon]
            # eval_pred_terminated = eval_pred_terminated.transpose(1, 0)  # [49, horizon]

            # 计算MSE
            # print(f"Computing MSE for {num_trajectories} trajectories...")
            # print(f"True trajectories shape: {true_next_observations.shape}")
            # print(f"Pred trajectories shape: {eval_pred_next_observations.shape}")

            # 计算每条轨迹的平均MSE
            trajectory_mses = []
            reward_mses = []
            for traj_idx in range(num_trajectories):
                traj_mse = np.mean((eval_pred_next_observations[traj_idx] -
                                  true_next_observations[traj_idx]) ** 2)
                trajectory_mses.append(traj_mse)
                traj_reward_mse = np.mean(
                    (eval_pred_rewards[traj_idx] - true_rewards[traj_idx]) ** 2
                )
                reward_mses.append(traj_reward_mse)

            # 计算总体统计
            trajectory_mses = np.array(trajectory_mses)
            reward_mses = np.array(reward_mses)
            avg_obs_error = float(np.mean(trajectory_mses))
            std_obs_error = float(np.std(trajectory_mses))
            min_obs_error = float(np.min(trajectory_mses))
            max_obs_error = float(np.max(trajectory_mses))
            avg_reward_error = float(np.mean(reward_mses))
            std_reward_error = float(np.std(reward_mses))
            min_reward_error = float(np.min(reward_mses))
            max_reward_error = float(np.max(reward_mses))

            # print(f"Trajectory MSE Statistics:")
            # print(f"  Average: {avg_obs_error:.6f}")
            # print(f"  Std: {std_obs_error:.6f}")
            # print(f"  Min: {min_obs_error:.6f}")
            # print(f"  Max: {max_obs_error:.6f}")

            # 记录到日志
            if logger is not None:
                logger.log_data(
                    "model_eval",
                    {
                        "env_step": env_steps,
                        "horizon": horizon,
                        "avg_obs_mse": avg_obs_error,
                        "std_obs_mse": std_obs_error,
                        "min_obs_mse": min_obs_error,
                        "max_obs_mse": max_obs_error,
                        "avg_reward_mse": avg_reward_error,
                        "std_reward_mse": std_reward_error,
                        "min_reward_mse": min_reward_error,
                        "max_reward_mse": max_reward_error,
                    },
                )


        sac_buffer.add_batch(
            obs[~accum_terminated],
            action[~accum_terminated],
            pred_next_obs[~accum_terminated],
            pred_rewards[~accum_terminated, 0],
            pred_terminated[~accum_terminated, 0],
            pred_truncated[~accum_terminated]
        )
        num_added += (~accum_terminated).sum()
        obs = pred_next_obs
        accum_terminated |= pred_terminated.squeeze()


def maybe_replace_sac_buffer(
        sac_buffer: Optional[mbrl.util.ReplayBuffer],
        obs_shape: Sequence[int],
        act_shape: Sequence[int],
        new_capacity: int,
        seed: int,
) -> mbrl.util.ReplayBuffer:
    if sac_buffer is None or new_capacity != sac_buffer.capacity:
        if sac_buffer is None:
            rng = np.random.default_rng(seed=seed)
        else:
            rng = sac_buffer.rng
        new_buffer = mbrl.util.ReplayBuffer(new_capacity, obs_shape, act_shape, rng=rng)
        if sac_buffer is None:
            return new_buffer
        obs, action, next_obs, reward, terminated, truncated, Z, W, U = sac_buffer.get_all().astuple()
        new_buffer.add_batch(obs, action, next_obs, reward, terminated, truncated)
        return new_buffer
    return sac_buffer


def train(
        env: gym.Env,
        test_env: gym.Env,
        termination_fn: mbrl.types.TermFnType,
        cfg: omegaconf.DictConfig,
        silent: bool = False,
        work_dir: Optional[str] = None,
) -> np.float32:
    # ------------------- Initialization -------------------
    debug_mode = cfg.get("debug_mode", False)

    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape

    exploration_type_env = cfg.overrides.exploration_type_env

    mbrl.planning.complete_agent_cfg(env, cfg.algorithm.agent)
    agent = SACAgent(pytorch_sac_pranz24.SAC(cfg.algorithm.agent.num_inputs, env.action_space, cfg.algorithm.agent.args))
    if work_dir == None:
        print("Running MBPO algorithm from a fresh start!")
        work_dir = os.getcwd()
        load_checkpoints = False
    else:
        print("Running MBPO algorithm from a checkpoint!")
        print(f"Using checkpoints from folder {work_dir}")
        load_checkpoints = True

    # ------------------- Create Logger -------------------
    logger = mbrl.util.Logger(work_dir)
    logger.register_group(
        mbrl.constants.RESULTS_LOG_NAME,
        mbrl.constants.MBPO_LOG_FORMAT,
        color="green",
        dump_frequency=1,
    )
    logger.register_group(
        "model_eval",
        MODEL_EVAL_LOG_FORMAT,
        color="yellow",
        dump_frequency=1,
    )

    save_video = cfg.get("save_video", False)
    video_recorder = VideoRecorder(work_dir if save_video else None)

    rng = np.random.default_rng(seed=cfg.seed)
    torch_generator = torch.Generator(device=cfg.device)
    if cfg.seed is not None:
        torch_generator.manual_seed(cfg.seed)

    # -------------- Create initial overrides. dataset --------------
    dynamics_model = mbrl.util.common.create_one_dim_tr_model(cfg, obs_shape, act_shape)
    use_double_dtype = cfg.algorithm.get("normalize_double_precision", False)
    dtype = np.double if use_double_dtype else np.float32
    replay_buffer = mbrl.util.common.create_replay_buffer(
        cfg,
        obs_shape,
        act_shape,
        rng=rng,
        obs_type=dtype,
        action_type=dtype,
        reward_type=dtype,
        z_shape=(env.action_space.shape[0],),
        w_shape=(env.action_space.shape[0],),
    )
    random_explore = cfg.algorithm.random_initial_explore
    mbrl.util.common.rollout_agent_trajectories(
        env,
        cfg.algorithm.initial_exploration_steps,
        mbrl.planning.RandomAgent(env) if random_explore else agent,
        {} if random_explore else {"sample": True, "batched": False},
        replay_buffer=replay_buffer,
    )

    # ---------------------------------------------------------
    # --------------------- Training Loop ---------------------
    rollout_batch_size = (
            cfg.overrides.effective_model_rollouts_per_step * cfg.algorithm.freq_train_model
    )
    trains_per_epoch = int(
        np.ceil(cfg.overrides.epoch_length / cfg.overrides.freq_train_model)
    )
    #Network reset
    critic_reset = cfg.algorithm.critic_reset
    critic_reset_every_step = cfg.algorithm.critic_reset_every_step
    critic_reset_factor = cfg.algorithm.critic_reset_factor

    updates_made = 0
    env_steps = 0
    model_env = mbrl.models.ModelEnv(
        env, dynamics_model, termination_fn, None, generator=torch_generator
    )
    model_trainer = mbrl.models.ModelTrainer(
        dynamics_model,
        optim_lr=cfg.overrides.model_lr,
        weight_decay=cfg.overrides.model_wd,
        logger=None if silent else logger,
    )
    best_eval_reward = -np.inf
    epoch = 0
    sac_buffer = None
    while env_steps < cfg.overrides.num_steps:
        rollout_length = int(
            mbrl.util.math.truncated_linear(
                *(cfg.overrides.rollout_schedule + [epoch + 1])
            )
        )
        sac_buffer_capacity = rollout_length * rollout_batch_size * trains_per_epoch
        sac_buffer_capacity *= cfg.overrides.num_epochs_to_retain_sac_buffer
        sac_buffer = maybe_replace_sac_buffer(
            sac_buffer, obs_shape, act_shape, sac_buffer_capacity, cfg.seed
        )
        obs, terminated, truncated = None, False, False
        if exploration_type_env == "pink":
            action_noise = cn.powerlaw_psd_gaussian(1, (env.action_space.shape[0], cfg.overrides.epoch_length), random_state=rng)

        for steps_epoch in range(cfg.overrides.epoch_length):
            if steps_epoch == 0 or terminated or truncated:
                obs, _ = env.reset()
                terminated = False
                truncated = False
            # --- Doing env step and adding to model dataset ---
            if exploration_type_env == "pink":
                next_obs, reward, terminated, truncated, _ = mbrl.util.common.step_env_and_add_to_buffer_eps(
                    env, obs, agent, {}, replay_buffer, eps=action_noise[:, steps_epoch])
            elif exploration_type_env == "white":
                next_obs, reward, terminated, truncated , _ = mbrl.util.common.step_env_and_add_to_buffer(
                    env, obs, agent, {"sample":True}, replay_buffer
                )
            elif exploration_type_env == "det":
                next_obs, reward, terminated, truncated, _ = mbrl.util.common.step_env_and_add_to_buffer(
                    env, obs, agent, {}, replay_buffer
                )
            else:
                print("Pls choose pink, white or det as exploration_type_env!")
                raise NotImplementedError
            # --------------- Model Training -----------------
            if (env_steps + 1) % cfg.overrides.freq_train_model == 0:
                mbrl.util.common.train_model_and_save_model_and_data(
                    dynamics_model,
                    model_trainer,
                    cfg.overrides,
                    replay_buffer,
                    work_dir=work_dir,
                )

                # --------- Rollout new model and store imagined trajectories --------
                # Batch all rollouts for the next freq_train_model steps together
                rollout_model_and_populate_sac_buffer(
                    model_env,
                    replay_buffer,
                    agent,
                    sac_buffer,
                    cfg.algorithm.sac_samples_action,
                    rollout_length,
                    rollout_batch_size,
                    env_steps,
                    env,
                    logger
                )

                if debug_mode:
                    print(
                        f"Epoch: {epoch}. "
                        f"SAC buffer size: {len(sac_buffer)}. "
                        f"Rollout length: {rollout_length}. "
                        f"Steps: {env_steps}"
                    )

            # --------------- Agent Training ----------------
            #SAC critic network reset
            if critic_reset and env_steps%critic_reset_every_step==0:
                agent.sac_agent.critic.reset_weights(critic_reset_factor)

            for _ in range(cfg.overrides.num_sac_updates_per_step):
                use_real_data = rng.random() < cfg.algorithm.real_data_ratio
                which_buffer = replay_buffer if use_real_data else sac_buffer
                if (env_steps + 1) % cfg.overrides.sac_updates_every_steps != 0 or len(
                        which_buffer
                ) < cfg.overrides.sac_batch_size:
                    break  # only update every once in a while

                agent.sac_agent.update_parameters(
                    which_buffer,
                    cfg.overrides.sac_batch_size,
                    updates_made,
                    logger,
                    reverse_mask=True,
                )
                updates_made += 1
                if not silent and updates_made % cfg.log_frequency_agent == 0:
                    logger.dump(updates_made, save=True)

            # ------ Epoch ended (evaluate and save model) ------
            if (env_steps + 1) % cfg.overrides.epoch_length == 0:
                avg_reward, std_reward = mbrl.util.common.evaluate(
                    test_env, agent, cfg.algorithm.num_eval_episodes, video_recorder
                )
                logger.log_data(
                    mbrl.constants.RESULTS_LOG_NAME,
                    {
                        "epoch": epoch,
                        "env_step": env_steps,
                        "episode_reward": avg_reward,
                        "episode_reward_std": std_reward,
                        "rollout_length": rollout_length,
                    },
                )

                if avg_reward > best_eval_reward:
                    video_recorder.save(f"{epoch}.mp4")
                    best_eval_reward = avg_reward
                    agent.sac_agent.save_checkpoint(
                        ckpt_path=os.path.join(work_dir, "sac.pth")
                    )
                epoch += 1

            env_steps += 1
            obs = next_obs
    return np.float32(best_eval_reward)
