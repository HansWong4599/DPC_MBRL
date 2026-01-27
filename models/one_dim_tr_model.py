# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

import mbrl.models.util as model_util
import mbrl.types
import mbrl.util.math

from .model import Ensemble, Model

MODEL_LOG_FORMAT = [
    ("train_iteration", "I", "int"),
    ("epoch", "E", "int"),
    ("train_dataset_size", "TD", "int"),
    ("val_dataset_size", "VD", "int"),
    ("model_loss", "MLOSS", "float"),
    ("model_score", "MSCORE", "float"),
    ("model_val_score", "MVSCORE", "float"),
    ("model_best_val_score", "MBVSCORE", "float"),
]


def rbf_kernel(x: torch.Tensor, y: torch.Tensor, length_scale=1.0):
    # x, y shape: [E, F, B, 1] and [E, F, 1, B] return [E,B,B]
    return torch.exp(-1. * torch.sum((x - y) ** 2, dim=1) / (2 * (length_scale ** 2)))

def calculate_kernel_matrix(dataset, kernel=rbf_kernel, **kwargs):
    """
        dataset: shape [ensemble_num, batch, features] (on training) or [batch, features] (on evaluation)
        Returns: [ensemble_num, batch, batch] or [batch, batch]
    """

    is_2d = False
    if dataset.dim() == 2:  # [batch, features]
        dataset = dataset.unsqueeze(0)  # [1, batch, features]
        is_2d = True
    # dataset 原本是[E,B,F]
    tensor = dataset.permute(0, 2, 1)  # [E, F, B]
    tensor1 = tensor.unsqueeze(3)  # [E, F, B, 1]
    tensor2 = tensor.unsqueeze(2)  # [E, F, 1, B]
    result = kernel(tensor1, tensor2, **kwargs)  # [E, batch, batch]

    if is_2d:
        result = result.squeeze(0)  # [batch, batch]
    return result

# 在这里添加 NMMR_loss 函数
def NMMR_loss(model_output, target, kernel_matrix, loss_name: str):

    # model_output: [Ensemble size, Batch size, Feature]
    # target: [Ensemble size, Batch size, Feature]
    # K: [Ensemble size, B, B]

    losses = []
    for i in range(model_output.shape[0]):  # 遍历每个模型
        residual = target[i] - model_output[i]  # [B, model_out_num(next_obs_num+reward_num)]
        n = residual.shape[0]
        K = kernel_matrix[i] # [B, B]

        if loss_name == "U_statistic":
            # calculate U statistic
            K.fill_diagonal_(0)
            loss_i = (residual.T @ K @ residual) / (n * (n - 1))
        elif loss_name == "V_statistic":
            # calculate V statistic
            loss_i = (residual.T @ K @ residual) / (n ** 2)  # [features, features] D*D

        diag_loss = torch.diagonal(loss_i)  # loss_i 是一个 modelout * modelout 的loss matrix， 对应就是一个多输出回归，所以只取对角线。
        losses.append(diag_loss)

    return torch.stack(losses)  # [ensemble, D] ensemble 个 对角线loss

class OneDTransitionRewardModel(Model):
    """Wrapper class for 1-D dynamics models.

    This model functions as a wrapper for another model to convert transition
    batches into 1-D transition reward models. It also provides
    data manipulations that are common when using dynamics models with 1-D observations
    and actions, so that users don't have to manipulate the underlying model's
    inputs and outputs directly (e.g., predicting delta observations, input
    normalization).

    The wrapper assumes that the wrapped model inputs/outputs will be consistent with

        [pred_obs_{t+1}, pred_rewards_{t+1} (optional)] = model([obs_t, action_t]).

    To use with :class:mbrl.models.ModelEnv`, the wrapped model must define methods
    ``reset_1d`` and ``sample_1d``.

    Args:
        model (:class:`mbrl.model.Model`): the model to wrap.
        target_is_delta (bool): if ``True``, the predicted observations will represent
            the difference respect to the input observations.
            That is, ignoring rewards, pred_obs_{t + 1} = obs_t + model([obs_t, act_t]).
            Defaults to ``True``. Can be deactivated per dimension using ``no_delta_list``.
        normalize (bool): if true, the wrapper will create a normalizer for model inputs,
            which will be used every time the model is called using the methods in this
            class. Assumes the given base model has an attributed ``in_size``.
            To update the normalizer statistics, the user needs to call
            :meth:`update_normalizer` before using the model. Defaults to ``False``.
        normalize_double_precision (bool): if ``True``, the normalizer will work with
            double precision.
        learned_rewards (bool): if ``True``, the wrapper considers the last output of the model
            to correspond to rewards predictions, and will use it to construct training
            targets for the model and when returning model predictions. Defaults to ``True``.
        obs_process_fn (callable, optional): if provided, observations will be passed through
            this function before being given to the model (and before the normalizer also).
            The processed observations should have the same dimensions as the original.
            Defaults to ``None``.
        no_delta_list (list(int), optional): if provided, represents a list of dimensions over
            which the model predicts the actual observation and not just a delta.
        num_elites (int, optional): if provided, only the best ``num_elites`` models according
            to validation score are used when calling :meth:`predict`. Defaults to
            ``None`` which means that all models will always be included in the elite set.
    """

    def __init__(
        self,
        model: Model,
        target_is_delta: bool = True,
        normalize: bool = False,
        normalize_double_precision: bool = False,
        learned_rewards: bool = True,
        obs_process_fn: Optional[mbrl.types.ObsProcessFnType] = None,
        no_delta_list: Optional[List[int]] = None,
        num_elites: Optional[int] = None,
        use_proxy: bool = False,
        proxy_kernel_normalize: bool = False,
        proxy_kernel_length_scale: float = 1.0,
    ):
        super().__init__(model.device)
        self.model = model
        self.input_normalizer: Optional[mbrl.util.math.Normalizer] = None
        if normalize:
            self.input_normalizer = mbrl.util.math.Normalizer(
                self.model.in_size,
                self.model.device,
                dtype=torch.double if normalize_double_precision else torch.float,
            )
        self.device = self.model.device
        self.learned_rewards = learned_rewards
        self.target_is_delta = target_is_delta
        self.no_delta_list = no_delta_list if no_delta_list else []
        self.obs_process_fn = obs_process_fn

        self.num_elites = num_elites
        if not num_elites and isinstance(self.model, Ensemble):
            self.num_elites = self.model.num_members

        self.use_proxy = use_proxy
        self.proxy_kernel_normalize = proxy_kernel_normalize and use_proxy
        self.proxy_kernel_length_scale = proxy_kernel_length_scale
        # W pool for proxy marginalization at inference
        self._W_pool: Optional[np.ndarray] = None
        # default number of W samples to use when marginalizing
        self.num_w_samples: int = 128
        # chunk size for MC evaluation to limit memory
        self.w_mc_chunk_size: int = 16
        # Normalizers for proxy features
        self.kernel_normalizer: Optional[mbrl.util.math.Normalizer] = None

    def set_W_pool(self, W: Optional[np.ndarray], num_w_samples: Optional[int] = None):
        """Sets the W sample pool used for proxy marginalization at inference.

        Args:
            W (np.ndarray or None): Array of shape [N, action_dim]. If None or empty, pool is cleared.
            num_w_samples (int, optional): How many W samples to draw per (s,a). If provided, updates internal default.
        """
        if num_w_samples is not None and num_w_samples > 0:
            self.num_w_samples = int(num_w_samples)
        if W is None or (hasattr(W, "size") and W.size == 0):
            self._W_pool = None
            return
        W = np.asarray(W)
        if W.ndim == 1:
            W = W[None, :]
        self._W_pool = W
    def _get_model_input(
        self,
        obs: mbrl.types.TensorType,
        action: mbrl.types.TensorType,
        W: mbrl.types.TensorType = None,
    ) -> torch.Tensor:
        if self.obs_process_fn:
            obs = self.obs_process_fn(obs)
        obs = model_util.to_tensor(obs).to(self.device)
        action = model_util.to_tensor(action).to(self.device)

        inputs = [obs, action]

        if W is not None:
            W = model_util.to_tensor(W).to(self.device)
            inputs.append(W)

        model_in = torch.cat(inputs, dim=obs.ndim - 1)

        if self.input_normalizer:
            # Normalizer lives on device
            model_in = self.input_normalizer.normalize(model_in).float().to(self.device)
        return model_in

    def _get_kernel_matrix(self, obs, action, Z, kernel_fn=rbf_kernel, **kwargs):
        # 保证 obs、action、Z 都是 torch.Tensor
        obs = model_util.to_tensor(obs).to(self.device)
        action = model_util.to_tensor(action).to(self.device)
        Z = model_util.to_tensor(Z).to(self.device)
        kernel_inputs = torch.cat([obs, action, Z], dim=obs.ndim - 1)
        if self.proxy_kernel_normalize and self.kernel_normalizer is not None:
            orig_shape = kernel_inputs.shape
            kernel_inputs = kernel_inputs.reshape(-1, orig_shape[-1])
            kernel_inputs = self.kernel_normalizer.normalize(kernel_inputs)
            kernel_inputs = kernel_inputs.reshape(orig_shape)
        kernel_kwargs = dict(kwargs)
        kernel_kwargs.setdefault("length_scale", self.proxy_kernel_length_scale)
        kernel_matrix = calculate_kernel_matrix(
            kernel_inputs, kernel=kernel_fn, **kernel_kwargs
        )
        return kernel_matrix

    def _process_batch(
        self, batch: mbrl.types.TransitionBatch, _as_float: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs, action, next_obs, reward, _, _, Z, W, _= batch.astuple()

        ##生成模型output
        if self.target_is_delta:
            target_obs = next_obs - obs
            for dim in self.no_delta_list:
                target_obs[..., dim] = next_obs[..., dim]
        else:
            target_obs = next_obs
        target_obs = model_util.to_tensor(target_obs).to(self.device)

        if self.learned_rewards:
            reward = model_util.to_tensor(reward).to(self.device).unsqueeze(reward.ndim)
            target = torch.cat([target_obs, reward], dim=obs.ndim - 1)
        else:
            target = target_obs

        if self.use_proxy:
            # obs = obs[..., :-1] # 去掉W
            kernel_matrix_train = self._get_kernel_matrix(obs, action, Z)
            model_in = self._get_model_input(obs, action, W)
            return model_in.float(), target.float(), kernel_matrix_train.float()

        else:
            model_in = self._get_model_input(obs, action, None)
            return model_in.float(), target.float(), _


    def forward(self, x: torch.Tensor, *args, **kwargs) -> Tuple[torch.Tensor, ...]:
        """Calls forward method of base model with the given input and args."""
        return self.model.forward(x, *args, **kwargs)

    def update_normalizer(self, batch: mbrl.types.TransitionBatch):
        """Updates the normalizer statistics using the batch of transition data.

        The normalizer will compute mean and standard deviation the obs and action in
        the transition. If an observation processing function has been provided, it will
        be called on ``obs`` before updating the normalizer.

        Args:
            batch (:class:`mbrl.types.TransitionBatch`): The batch of transition data.
                Only obs and action will be used, since these are the inputs to the model.
        """
        if self.input_normalizer is None:
            return
        obs, action = batch.obs, batch.act
        W = batch.W

        if obs.ndim == 1:
            obs = obs[None, :]
            action = action[None, :]
            if W is not None:
                W = W[None, :]
        if self.obs_process_fn:
            obs = self.obs_process_fn(obs)

        if self.use_proxy and W is not None:
            if W.ndim == 1:
                W = W[:, None]
            model_in_np = np.concatenate([obs, action, W], axis=obs.ndim - 1)
        else:
            model_in_np = np.concatenate([obs, action], axis=obs.ndim - 1)

        self.input_normalizer.update_stats(model_in_np)

    def update_proxy_statistics(self, batch: mbrl.types.TransitionBatch):
        if not self.use_proxy:
            return

        def _ensure_2d(array: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if array is None:
                return None
            array = np.asarray(array)
            if array.ndim == 1:
                array = array[None, :]
            else:
                array = array.reshape(-1, array.shape[-1])
            return array

        obs = _ensure_2d(batch.obs)
        action = _ensure_2d(batch.act)
        Z = _ensure_2d(getattr(batch, "Z", None))
        if obs is None or action is None or Z is None:
            return

        kernel_inputs = np.concatenate([obs, action, Z], axis=1)

        dtype = (
            torch.double
            if self.input_normalizer
            and self.input_normalizer.mean.dtype == torch.double
            else torch.float
        )

        if self.kernel_normalizer is None:
            self.kernel_normalizer = mbrl.util.math.Normalizer(
                kernel_inputs.shape[1], self.device, dtype=dtype
            )
        self.kernel_normalizer.update_stats(kernel_inputs)


    def loss(
        self,
        batch: mbrl.types.TransitionBatch,
        target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        assert target is None
        if self.use_proxy:
            model_in, target, kernel_matrix_train = self._process_batch(batch)
            model_output, _ = self.forward(model_in, use_propagation=False)  ##依然用MLP的模型，只是loss是自己的loss。这个函数会返回两个值，一个mean，一个logvar,后者不要
            loss_value = NMMR_loss(model_output, target, kernel_matrix_train, 'V_statistic').sum()  #训练时候，用标量，方便计算梯度
            meta = {
                'loss_type': 'NMMR',
                'kernel_matrix_shape': kernel_matrix_train.shape
            }
            return loss_value, meta
        else:
            model_in, target, _ = self._process_batch(batch)
            return self.model.loss(model_in, target=target)

    def update(
        self,
        batch: mbrl.types.TransitionBatch,
        optimizer: torch.optim.Optimizer,
        target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        assert target is None
        if self.use_proxy:
            optimizer.zero_grad()
            loss_value, meta = self.loss(batch, target)
            loss_value.backward()
            optimizer.step()
            return loss_value.item(), meta
        else:
            model_in, target, _ = self._process_batch(batch)
            return self.model.update(model_in, optimizer, target=target)

    def eval_score(
        self,
        batch: mbrl.types.TransitionBatch,
        target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        assert target is None    ##训练的时候是[ensemble num, batch, feature]训练，评估的时候就是用一组数据[batch, feature]评估，然后扩充到ensemble_num个
        with torch.no_grad():
            if self.use_proxy:
                model_in, target, kernel_matrix_train = self._process_batch(batch)
                model_output, _ = self.forward(model_in, use_propagation=False)
                target = target.repeat((self.model.num_members, 1, 1)) #复制数据，对 ensemble 的每个成员都提供同一个目标标签。
                kernel_matrix_train = kernel_matrix_train.repeat((self.model.num_members, 1, 1))
                loss_value = NMMR_loss(model_output, target, kernel_matrix_train, 'V_statistic') # 评估时，要张量，看表现
                meta = {
                    'loss_type': 'NMMR',
                    'kernel_matrix_shape': kernel_matrix_train.shape
                }
                return loss_value, meta
            else:
                model_in, target, _ = self._process_batch(batch)
                return self.model.eval_score(model_in, target=target)

    def get_output_and_targets(
        self, batch: mbrl.types.TransitionBatch
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """Returns the model output and the target tensors given a batch of transitions.

        This method constructs input and targets from the information in the batch,
        then calls `self.model.forward()` on them and returns the value.
        No gradient information will be kept.

        Args:
            batch (transition batch): a batch of transition to train the model.

        Returns:
            (tuple(tensor), tensor): the model outputs and the target for this batch.
        """
        with torch.no_grad():
            model_in, target, _ = self._process_batch(batch)
            output = self.model.forward(model_in)
        return output, target

    def sample(
        self,
        act: torch.Tensor,
        model_state: Dict[str, torch.Tensor],
        deterministic: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Dict[str, torch.Tensor]],
    ]:
        """Samples next observations and rewards from the underlying 1-D model.

        This wrapper assumes that the underlying model's sample method returns a tuple
        with just one tensor, which concatenates next_observation and reward.

        Args:
            act (tensor): the action at.
            model_state (tensor): the model state st.
            deterministic (bool): if ``True``, the model returns a deterministic
                "sample" (e.g., the mean prediction). Defaults to ``False``.
            rng (random number generator): a rng to use for sampling.

        Returns:
            (tuple of two tensors): predicted next_observation (o_{t+1}) and rewards (r_{t+1}).
        """
        obs = model_util.to_tensor(model_state["obs"]).to(self.device)
        if self.use_proxy:
            # Monte Carlo marginalization over W sampled from replay buffer pool
            if self._W_pool is None or self._W_pool.shape[0] == 0:
                raise RuntimeError(
                    "Proxy marginalization requested but W pool is empty. "
                    "Call `set_W_pool` with proxy samples before rollout."
                )
            B = model_state["obs"].shape[0]
            device = model_state["obs"].device
            # choose K W samples
            K = min(self.num_w_samples, self._W_pool.shape[0])
            idx = np.random.choice(self._W_pool.shape[0], size=K, replace=False)
            W_samples = torch.as_tensor(
                self._W_pool[idx], device=device, dtype=act.dtype
            )  # [K, action_dim]
            # prepare accumulators
            sum_preds = None
            if not hasattr(self.model, "sample_1d"):
                raise RuntimeError(
                    "OneDTransitionRewardModel requires wrapped model to define method sample_1d"
                )
            # process in chunks of W to limit memory
            csz = max(1, int(self.w_mc_chunk_size))
            for start in range(0, K, csz):
                end = min(K, start + csz)
                W_chunk = W_samples[start:end]  # [c, da]
                c = W_chunk.shape[0]
                # tile obs, act, W
                obs_chunk = model_state["obs"].repeat_interleave(c, dim=0)
                act_chunk = act.repeat_interleave(c, dim=0)
                W_tiled = W_chunk.repeat(B, 1)
                model_in = self._get_model_input(obs_chunk, act_chunk, W_tiled)
                preds_chunk, _next_state_ignored = self.model.sample_1d(
                    model_in, model_state, rng=rng, deterministic=deterministic
                )  # [B*c, out_dim]
                preds_chunk = preds_chunk.view(B, c, -1).sum(dim=1)  # [B, out_dim]
                if sum_preds is None:
                    sum_preds = preds_chunk
                else:
                    sum_preds = sum_preds + preds_chunk
            preds = sum_preds / float(K)
            # carry over existing model state information (e.g., propagation indices)
            next_model_state = dict(model_state)
        else:
            model_in = self._get_model_input(model_state["obs"], act)
            if not hasattr(self.model, "sample_1d"):
                raise RuntimeError(
                    "OneDTransitionRewardModel requires wrapped model to define method sample_1d"
                )
            preds, next_model_state = self.model.sample_1d(
                model_in, model_state, rng=rng, deterministic=deterministic
            )
        next_observs = preds[:, :-1] if self.learned_rewards else preds
        if self.target_is_delta:
            tmp_ = next_observs + obs
            for dim in self.no_delta_list:
                tmp_[:, dim] = next_observs[:, dim]
            next_observs = tmp_
        rewards = preds[:, -1:] if self.learned_rewards else None
        next_model_state["obs"] = next_observs
        return next_observs, rewards, None, next_model_state

    def sample_plus_gaussians(
        self,
        act: torch.Tensor,
        model_state: Dict[str, torch.Tensor],
        deterministic: bool = False,
        rng: Optional[torch.Generator] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Dict[str, torch.Tensor]],
        torch.Tensor,
        torch.Tensor
    ]:
        """Samples next observations and rewards from the underlying 1-D model.

        This wrapper assumes that the underlying model's sample method returns a tuple
        with just one tensor, which concatenates next_observation and reward.

        Args:
            act (tensor): the action a_t
            model_state (tensor): the model state s_t
            deterministic (bool): if ``True``, the model returns a deterministic
                "sample" (e.g., the mean prediction). Defaults to ``False``.
            rng (random number generator): a rng to use for sampling.

        Returns:
            (tuple of nine tensors): predicted next_observation (o_{t+1}) and rewards (r_{t+1}), dones and model state,
            also for the m2ac algorithm:
            chosen_means is [model_input.shape[0], observationsize+1] Tensor of means chosen by model_indices
            chosen_stds is [model_input.shape[0], observationsize+1] Tensor of stds chosen by model_indices
            means_of_all_ensembles  is [ensemble_size,model_input.shape[0], observationsize+1] Tensor with
            the mean of every(ensemble_size many) MLP for each observation action pair
            stds_of_all_ensembles  is [ensemble_size,model_input.shape[0], observationsize+1] Tensor with
            the stds of every(ensemble_size many) MLP for each observation action pair
            model_indices is a Tensor[model_input.shape[0]] with random indices [0-ensemble_size) which
            tells which model was chosen for which observation
        """
        obs = model_util.to_tensor(model_state["obs"]).to(self.device)
        if self.use_proxy:
            if self._W_pool is None or self._W_pool.shape[0] == 0:
                raise RuntimeError(
                    "Proxy marginalization requested but W pool is empty. "
                    "Call `set_W_pool` with proxy samples before rollout."
                )
            batch_size = model_state["obs"].shape[0]
            device = obs.device
            replace = self._W_pool.shape[0] < batch_size
            idx = np.random.choice(self._W_pool.shape[0], size=batch_size, replace=replace)
            W_samples = torch.as_tensor(
                self._W_pool[idx], device=device, dtype=obs.dtype
            )
            model_in = self._get_model_input(model_state["obs"], act, W_samples)
        else:
            model_in = self._get_model_input(model_state["obs"], act)
        if not hasattr(self.model, "sample_1d"):
            raise RuntimeError(
                "OneDTransitionRewardModel requires wrapped model to define method sample_1d"
            )
        (preds, next_model_state, chosen_means, chosen_stds,
         means_of_all_ensembles, stds_of_all_ensembles, model_indices) = self.model.sample_1d_plus_gaussians(
            model_in, model_state, rng=rng, deterministic=deterministic
        )
        next_observs = preds[:, :-1] if self.learned_rewards else preds
        if self.target_is_delta:
            tmp_ = next_observs + obs
            for dim in self.no_delta_list:
                tmp_[:, dim] = next_observs[:, dim]
            next_observs = tmp_
        rewards = preds[:, -1:] if self.learned_rewards else None
        next_model_state["obs"] = next_observs
        return (next_observs, rewards, None, next_model_state, chosen_means, chosen_stds,
                means_of_all_ensembles,stds_of_all_ensembles,model_indices)

    def reset(
        self, obs: torch.Tensor, rng: Optional[torch.Generator] = None
    ) -> Dict[str, torch.Tensor]:
        """Calls reset on the underlying model.

        Args:
            obs (tensor): the observation from which the trajectory will be
                started. The actual value is ignore, only the shape is used.
            rng (`torch.Generator`, optional): an optional random number generator
                to use.

        Returns:
            (dict(str, tensor)): the model state necessary to continue the simulation.
        """
        if not hasattr(self.model, "reset_1d"):
            raise RuntimeError(
                "OneDTransitionRewardModel requires wrapped model to define method reset_1d"
            )
        obs = model_util.to_tensor(obs).to(self.device)
        model_state = {"obs": obs}
        model_state.update(self.model.reset_1d(obs, rng=rng))
        return model_state

    def save(self, save_dir: Union[str, pathlib.Path]):
        self.model.save(save_dir)
        if self.input_normalizer:
            self.input_normalizer.save(save_dir)

    def load(self, load_dir: Union[str, pathlib.Path]):
        self.model.load(load_dir)
        if self.input_normalizer:
            self.input_normalizer.load(load_dir)

    def set_elite(self, elite_indices: Sequence[int]):
        self.model.set_elite(elite_indices)

    def __len__(self):
        return len(self.model)

    def set_propagation_method(self, propagation_method: Optional[str] = None):
        if isinstance(self.model, Ensemble):
            self.model.set_propagation_method(propagation_method)
