from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FastSTIConfig:
    """
    FastSTI sampler config for PEMS08-style interface.

    Model interface expected:
        eps = model(diff_input, t, side_info, itp_info, cond_mask)

    where:
        diff_input: (B, 1, K, L)
    """

    train_steps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 0.2
    beta_schedule: str = "quadratic"
    accel_xi: Sequence[float] = (1e-4, 1e-3, 0.2, 0.3, 0.5, 0.9)

    order2_bootstrap_steps: int = 2
    order4_bootstrap_steps: int = 3

    eps: float = 1e-12
    time_shift_for_model: float = 0.0

    # keep behavior closer to your current impute code
    project_observed_each_step: bool = False

    # "merge" or "target_only"
    model_input_mode: str = "target_only"


class FastSTIReferenceSampler:
    """
    FastSTI / FastSTI-2 / FastSTI-4 sampler for PEMS08-style diffmodel.

    Expected model interface:
        eps = model(diff_input, t, side_info, itp_info, cond_mask)

    where:
        diff_input.shape == (B, 1, K, L)

    Notes:
    1. accelerated=False is the safest starting point.
    2. accelerated=True uses aligned continuous times; if your diffusion embedding
       originally only supports integer timesteps, use patch_continuous_diffusion_embedding().
    """

    def __init__(self, model: nn.Module, device: torch.device | str, cfg: Optional[FastSTIConfig] = None):
        self.model = model
        self.device = torch.device(device)
        self.cfg = cfg or FastSTIConfig()

        # Cache tables, but actual sampling still follows runtime tensor devices.
        self.alpha_bar = self._build_train_alpha_bar().to(self.device)   # (T+1,)
        self.phi_bar = self._build_accel_alpha_bar().to(self.device)     # (Tacc+1,)
        self.accel_times = self._build_aligned_times().to(self.device)   # (Tacc+1,), in [0, T]

    # ------------------------------------------------------------------
    # schedule helpers
    # ------------------------------------------------------------------
    def _build_train_alpha_bar(self) -> torch.Tensor:
        T = self.cfg.train_steps
        schedule = self.cfg.beta_schedule.lower()

        if schedule == "quadratic":
            betas = torch.linspace(math.sqrt(self.cfg.beta_start), math.sqrt(self.cfg.beta_end), T) ** 2
        elif schedule == "linear":
            betas = torch.linspace(self.cfg.beta_start, self.cfg.beta_end, T)
        elif schedule == "cosine":
            s = 0.008
            steps = torch.arange(T + 1, dtype=torch.float32)
            f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
            alpha_bar = f / f[0]
            return alpha_bar.clamp(min=self.cfg.eps, max=1.0)
        else:
            raise ValueError(f"Unsupported beta schedule: {self.cfg.beta_schedule}")

        alphas = 1.0 - betas
        alpha_bar = torch.cat([torch.ones(1), torch.cumprod(alphas, dim=0)], dim=0)
        return alpha_bar.clamp(min=self.cfg.eps, max=1.0)

    def _build_accel_alpha_bar(self) -> torch.Tensor:
        xi = torch.tensor(self.cfg.accel_xi, dtype=torch.float32)
        phi = 1.0 - xi
        phi_bar = torch.cat([torch.ones(1), torch.cumprod(phi, dim=0)], dim=0)
        return phi_bar.clamp(min=self.cfg.eps, max=1.0)

    def _build_aligned_times(self) -> torch.Tensor:
        """
        Build aligned accelerated times tau[c], c=0..Tacc, each in [0, T].
        """
        sqrt_train = torch.sqrt(self.alpha_bar)
        sqrt_acc = torch.sqrt(self.phi_bar)

        T = self.cfg.train_steps
        Tacc = len(self.cfg.accel_xi)
        tau = torch.zeros(Tacc + 1, dtype=torch.float32)

        for c in range(1, Tacc + 1):
            target = sqrt_acc[c]

            if target >= sqrt_train[0]:
                tau[c] = 0.0
                continue
            if target <= sqrt_train[-1]:
                tau[c] = float(T)
                continue

            mask = (sqrt_train[:-1] >= target) & (target >= sqrt_train[1:])
            idxs = torch.nonzero(mask, as_tuple=False)
            if len(idxs) == 0:
                tau[c] = float(T)
                continue

            idx = int(idxs[0].item())
            denom = (sqrt_train[idx] - sqrt_train[idx + 1]).clamp(min=self.cfg.eps)
            frac = (sqrt_train[idx] - target) / denom
            tau[c] = float(idx) + float(frac)

        return tau.clamp(min=0.0, max=float(T))

    def _alpha_bar_at_train_time(self, t: torch.Tensor | float) -> torch.Tensor:
        """
        Interpolate sqrt(alpha_bar) linearly in continuous train time, then square it.
        Device follows the input t instead of fixed self.device.
        """
        if isinstance(t, torch.Tensor):
            target_device = t.device
        else:
            target_device = self.alpha_bar.device

        t = torch.as_tensor(t, device=target_device, dtype=torch.float32)
        t = t.clamp(0.0, float(self.cfg.train_steps))

        low = torch.floor(t).long()
        high = torch.ceil(t).long()
        w = t - low.float()

        sqrt_train = torch.sqrt(self.alpha_bar).to(target_device)
        sqrt_ab = (1.0 - w) * sqrt_train[low] + w * sqrt_train[high]
        return torch.clamp(sqrt_ab * sqrt_ab, min=self.cfg.eps, max=1.0)

    def get_sampling_times(self, accelerated: bool, device=None) -> torch.Tensor:
        if device is None:
            device = self.alpha_bar.device
        if accelerated:
            return self.accel_times.to(device).clone()
        return torch.arange(0, self.cfg.train_steps + 1, device=device, dtype=torch.float32)

    # ------------------------------------------------------------------
    # model helpers
    # ------------------------------------------------------------------
    def _build_model_input(
        self,
        x_t: torch.Tensor,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build single-channel input to match your PEMS08 code:
            diff_input = ((1-cond_mask) * x_t).unsqueeze(1)

        If model_input_mode == "merge", observed values are projected back into x_t.
        """
        if self.cfg.model_input_mode == "merge":
            cur = observed_data * cond_mask + x_t * (1.0 - cond_mask)
        elif self.cfg.model_input_mode == "target_only":
            cur = x_t * (1.0 - cond_mask)
        else:
            raise ValueError(f"Unsupported model_input_mode: {self.cfg.model_input_mode}")

        return cur.unsqueeze(1)  # (B,1,K,L)

    def _predict_eps(
        self,
        x_t: torch.Tensor,
        t_train: float | torch.Tensor,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compatible with:
            model(diff_input, t, side_info, itp_info, cond_mask)
        """
        B = x_t.shape[0]
        diff_input = self._build_model_input(x_t, observed_data, cond_mask)

        t_train = torch.as_tensor(t_train, device=x_t.device, dtype=torch.float32)

        if t_train.ndim == 0:
            t_train = torch.full((B,), float(t_train.item()), device=x_t.device, dtype=torch.float32)
        elif t_train.ndim == 1 and t_train.shape[0] == 1:
            t_train = t_train.repeat(B)
        elif t_train.ndim == 1 and t_train.shape[0] == B:
            pass
        else:
            raise ValueError(f"Unexpected timestep tensor shape: {tuple(t_train.shape)}")

        model_t = t_train + float(self.cfg.time_shift_for_model)

        # integer-like -> long
        # continuous aligned times -> float
        if torch.allclose(model_t, model_t.round(), atol=1e-6):
            model_t = model_t.round().long()

        diff_input = diff_input.to(x_t.device)
        side_info = side_info.to(x_t.device)
        itp_info = itp_info.to(x_t.device)
        cond_mask = cond_mask.to(x_t.device)

        return self.model(diff_input, model_t, side_info, itp_info, cond_mask)

    def _project_observed(self, x: torch.Tensor, observed_data: torch.Tensor, cond_mask: torch.Tensor) -> torch.Tensor:
        if not self.cfg.project_observed_each_step:
            return x
        return observed_data * cond_mask + x * (1.0 - cond_mask)

    # ------------------------------------------------------------------
    # pseudo numerical transfer
    # ------------------------------------------------------------------
    def transfer(
        self,
        x_t: torch.Tensor,
        eps_hat: torch.Tensor,
        t_cur: float | torch.Tensor,
        t_next: float | torch.Tensor,
    ) -> torch.Tensor:
        """
        Pseudo numerical transfer.
        """
        target_device = x_t.device
        target_dtype = x_t.dtype

        if not isinstance(t_cur, torch.Tensor):
            t_cur = torch.tensor([t_cur], device=target_device, dtype=torch.float32)
        else:
            t_cur = t_cur.to(device=target_device, dtype=torch.float32)

        if not isinstance(t_next, torch.Tensor):
            t_next = torch.tensor([t_next], device=target_device, dtype=torch.float32)
        else:
            t_next = t_next.to(device=target_device, dtype=torch.float32)

        ab_cur = self._alpha_bar_at_train_time(t_cur).to(device=target_device, dtype=target_dtype)
        ab_next = self._alpha_bar_at_train_time(t_next).to(device=target_device, dtype=target_dtype)

        ab_cur = ab_cur.view(-1, *([1] * (x_t.ndim - 1)))
        ab_next = ab_next.view(-1, *([1] * (x_t.ndim - 1)))

        sqrt_ab_cur = torch.sqrt(ab_cur)
        sqrt_ab_next = torch.sqrt(ab_next)

        denom = sqrt_ab_cur * (
            torch.sqrt((1.0 - ab_next) * ab_cur) +
            torch.sqrt((1.0 - ab_cur) * ab_next) +
            self.cfg.eps
        )
        coeff = (ab_next - ab_cur) / denom

        eps_hat = eps_hat.to(device=target_device, dtype=target_dtype)
        x_next = (sqrt_ab_next / sqrt_ab_cur) * x_t - coeff * eps_hat
        return x_next

    # ------------------------------------------------------------------
    # 2nd-order methods
    # ------------------------------------------------------------------
    @torch.no_grad()
    def ph2_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        x1 = self.transfer(x_t, e1, t_cur, t_next)
        x1 = self._project_observed(x1, observed_data, cond_mask)

        e2 = self._predict_eps(x1, t_next, observed_data, cond_mask, side_info, itp_info)
        e_hat = 0.5 * (e1 + e2)

        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    @torch.no_grad()
    def plms2_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        e_hist: List[torch.Tensor],
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(e_hist) < 1:
            raise RuntimeError("PLMS2 requires at least 1 historical gradient. Use PH2 bootstrap first.")

        e_t = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        e_hat = 0.5 * (3.0 * e_t - e_hist[-1])

        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    # ------------------------------------------------------------------
    # 4th-order methods
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prk4_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_mid = 0.5 * (float(t_cur) + float(t_next))

        e1 = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        x1 = self.transfer(x_t, e1, t_cur, t_mid)
        x1 = self._project_observed(x1, observed_data, cond_mask)

        e2 = self._predict_eps(x1, t_mid, observed_data, cond_mask, side_info, itp_info)
        x2 = self.transfer(x_t, e2, t_cur, t_mid)
        x2 = self._project_observed(x2, observed_data, cond_mask)

        e3 = self._predict_eps(x2, t_mid, observed_data, cond_mask, side_info, itp_info)
        x3 = self.transfer(x_t, e3, t_cur, t_next)
        x3 = self._project_observed(x3, observed_data, cond_mask)

        e4 = self._predict_eps(x3, t_next, observed_data, cond_mask, side_info, itp_info)
        e_hat = (e1 + 2.0 * e2 + 2.0 * e3 + e4) / 6.0

        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    @torch.no_grad()
    def plms4_step(
        self,
        x_t: torch.Tensor,
        t_cur: float,
        t_next: float,
        e_hist: List[torch.Tensor],
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        itp_info: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(e_hist) < 3:
            raise RuntimeError("PLMS4 requires at least 3 historical gradients. Use PRK4 bootstrap first.")

        e_t = self._predict_eps(x_t, t_cur, observed_data, cond_mask, side_info, itp_info)
        e_hat = (55.0 * e_t - 59.0 * e_hist[-1] + 37.0 * e_hist[-2] - 9.0 * e_hist[-3]) / 24.0

        x_next = self.transfer(x_t, e_hat, t_cur, t_next)
        x_next = self._project_observed(x_next, observed_data, cond_mask)
        return x_next, e_hat

    # ------------------------------------------------------------------
    # public sampling APIs
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_order2(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        n_samples: int,
        itp_info: torch.Tensor,
        accelerated: bool = True,
        x_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, K, L = observed_data.shape
        times = self.get_sampling_times(accelerated=accelerated, device=observed_data.device)
        n_steps = len(times) - 1

        outputs = torch.zeros(B, n_samples, K, L, device=observed_data.device)
        bootstrap_steps = min(self.cfg.order2_bootstrap_steps, n_steps)

        observed_data = observed_data.to(outputs.device)
        cond_mask = cond_mask.to(outputs.device)
        side_info = side_info.to(outputs.device)
        itp_info = itp_info.to(outputs.device)

        for s in range(n_samples):
            x_t = torch.randn_like(observed_data) if x_init is None else x_init.clone().to(observed_data.device)
            x_t = self._project_observed(x_t, observed_data, cond_mask)

            e_hist: List[torch.Tensor] = []

            for i in range(n_steps, 0, -1):
                t_cur = float(times[i].item())
                t_next = float(times[i - 1].item())
                done_steps = n_steps - i

                if done_steps < bootstrap_steps:
                    x_t, e_hat = self.ph2_step(
                        x_t, t_cur, t_next, observed_data, cond_mask, side_info, itp_info
                    )
                else:
                    x_t, e_hat = self.plms2_step(
                        x_t, t_cur, t_next, e_hist, observed_data, cond_mask, side_info, itp_info
                    )

                e_hist.append(e_hat)
                if len(e_hist) > 1:
                    e_hist.pop(0)

            outputs[:, s] = self._project_observed(x_t, observed_data, cond_mask).detach()

        return outputs

    @torch.no_grad()
    def sample_order4(
        self,
        observed_data: torch.Tensor,
        cond_mask: torch.Tensor,
        side_info: torch.Tensor,
        n_samples: int,
        itp_info: torch.Tensor,
        accelerated: bool = True,
        x_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, K, L = observed_data.shape
        times = self.get_sampling_times(accelerated=accelerated, device=observed_data.device)
        n_steps = len(times) - 1

        outputs = torch.zeros(B, n_samples, K, L, device=observed_data.device)
        bootstrap_steps = min(self.cfg.order4_bootstrap_steps, n_steps)

        observed_data = observed_data.to(outputs.device)
        cond_mask = cond_mask.to(outputs.device)
        side_info = side_info.to(outputs.device)
        itp_info = itp_info.to(outputs.device)

        for s in range(n_samples):
            x_t = torch.randn_like(observed_data) if x_init is None else x_init.clone().to(observed_data.device)
            x_t = self._project_observed(x_t, observed_data, cond_mask)

            e_hist: List[torch.Tensor] = []

            for i in range(n_steps, 0, -1):
                t_cur = float(times[i].item())
                t_next = float(times[i - 1].item())
                done_steps = n_steps - i

                if done_steps < bootstrap_steps:
                    x_t, e_hat = self.prk4_step(
                        x_t, t_cur, t_next, observed_data, cond_mask, side_info, itp_info
                    )
                else:
                    x_t, e_hat = self.plms4_step(
                        x_t, t_cur, t_next, e_hist, observed_data, cond_mask, side_info, itp_info
                    )

                e_hist.append(e_hat)
                if len(e_hist) > 3:
                    e_hist.pop(0)

            outputs[:, s] = self._project_observed(x_t, observed_data, cond_mask).detach()

        return outputs


def patch_continuous_diffusion_embedding(embedding_module: nn.Module) -> None:
    """
    Patch DiffusionEmbedding forward using your logic:
    - integer diffusion_step: direct indexing
    - float diffusion_step: linear interpolation

    Also guarantees:
    - embedding / step / projection always on same device
    - timestep is clamped to valid index range
    """

    required = ["embedding", "projection1", "projection2"]
    for name in required:
        if not hasattr(embedding_module, name):
            raise AttributeError(f"embedding_module missing required attribute: {name}")

    def _lerp_embedding(t: torch.Tensor) -> torch.Tensor:
        proj_weight = embedding_module.projection1.weight
        target_device = proj_weight.device
        target_dtype = proj_weight.dtype

        table = embedding_module.embedding.to(device=target_device, dtype=target_dtype)
        max_step = table.shape[0] - 1

        t = t.to(torch.float32).to(target_device)
        t = t.clamp(0.0, float(max_step))

        low_idx = torch.floor(t).long()
        high_idx = torch.ceil(t).long()

        low = table[low_idx]
        high = table[high_idx]

        frac = (t - low_idx.float()).unsqueeze(-1).to(device=target_device, dtype=target_dtype)
        return low + (high - low) * frac

    def _forward(diffusion_step: torch.Tensor) -> torch.Tensor:
        proj_weight = embedding_module.projection1.weight
        target_device = proj_weight.device
        target_dtype = proj_weight.dtype

        if diffusion_step.dtype in [torch.int32, torch.int64, torch.long]:
            step = diffusion_step.to(target_device)
            table = embedding_module.embedding.to(device=target_device, dtype=target_dtype)
            x = table[step.long()]
        else:
            x = _lerp_embedding(diffusion_step)

        x = x.to(device=target_device, dtype=target_dtype)
        x = embedding_module.projection1(x)
        x = F.silu(x)
        x = embedding_module.projection2(x)
        x = F.silu(x)
        return x

    embedding_module.forward = _forward