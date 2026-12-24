"""Goal-conditioned local memory for the selected NoMaD action only."""

import torch
from torch import nn


class SpatioTemporalMemory(nn.Module):
    """Read three past observations using the current six spatial queries.

    Inputs are chronological, with the current frame last. Returned weights
    are ordered [null, newest fine, newest coarse, ..., oldest coarse].
    The caller owns each route's content cache and the original action condition.
    """

    def __init__(self, variant="M7"):
        super().__init__()
        if variant not in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
            raise ValueError("Memory variant must be M1 through M7")
        self.variant = variant
        # M2 and M3 still have two independent projections and two readouts.
        channels = (1280 if variant == "M2" else 112, 112 if variant == "M3" else 1280)
        self.projections = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in channels)
        self.content_norms = nn.ModuleList(nn.LayerNorm(64) for _ in channels)
        self.position = nn.Linear(2, 64, bias=False)
        self.query_norm = nn.LayerNorm(64)
        self.readout = nn.MultiheadAttention(64, 4, batch_first=True)
        self.age_embedding = nn.Embedding(3, 8)
        self.scale_embedding = nn.Embedding(2, 8)
        self.score = nn.Sequential(nn.Linear(272, 64), nn.GELU(), nn.Linear(64, 1))
        self.out_proj = nn.Linear(128, 256, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.goal_projection = nn.Linear(256, 64) if variant != "M4" else None

    def project(self, fine, coarse):
        """Project finite [B,T,C,H,W] backbone maps, for any positive T.

        Outputs are two [B,T,H,W,64] grids. Position, time and goal are added
        only at read time so these grids can be cached across subgoal changes.
        """
        if (fine.ndim != 5 or coarse.ndim != 5 or fine.shape[:2] != coarse.shape[:2]
                or fine.shape[2] != 112 or coarse.shape[2] != 1280 or fine.shape[1] < 1):
            raise ValueError("Expected aligned [B,T,C,H,W] fine (112) and coarse (1280) features")
        sources = (coarse if self.variant == "M2" else fine,
                   fine if self.variant == "M3" else coarse)
        grids = []
        for x, projection, norm in zip(sources, self.projections, self.content_norms):
            features = projection(x.flatten(0, 1)).permute(0, 2, 3, 1)
            grids.append(norm(features).reshape(*x.shape[:2], *features.shape[1:]))
        return tuple(grids)

    def _read(self, grid, query, valid, repeat_current):
        """One attention distribution per frame, scale, query and head."""
        batch, frames, height, width, _ = grid.shape
        # A route may store half-precision grids even when inference uses FP32.
        grid = grid.to(dtype=query.dtype)
        if repeat_current:
            grid = grid[:, -1:].expand_as(grid)
        # Mask before attention, so invalid values cannot enter a weighted sum.
        values = grid.masked_fill(~valid[:, :, None, None, None], 0)
        values = values.reshape(batch * frames, height * width, 64)
        x = (torch.arange(width, device=grid.device, dtype=grid.dtype) + .5) * (2 / width) - 1
        y = (torch.arange(height, device=grid.device, dtype=grid.dtype) + .5) * (2 / height) - 1
        xy = torch.stack((x[None].expand(height, -1), y[:, None].expand(-1, width)), dim=-1)
        keys = values + self.position(xy.reshape(-1, 2))
        q = query[:, None].expand(-1, frames, -1, -1).reshape(batch * frames, 6, 64)
        result, _ = self.readout(q, keys, values, need_weights=False)
        return result.reshape(batch, frames, 6, 64)

    def forward(self, content, spatial_tokens, goal_token, valid_past=None, goal_mask=None,
                *, ages=None, uniform=False, repeat_current=False):
        """Return the action residual [B,256] and source weights [B,6,7].

        valid_past and optional age assignments follow the *input* ordering
        (oldest to newest). A goal mask of 1 suppresses the whole residual.
        """
        batch = spatial_tokens.shape[0]
        device = spatial_tokens.device
        if spatial_tokens.shape != (batch, 6, 64) or goal_token.shape != (batch, 256):
            raise ValueError("Expected [B,6,64] spatial tokens and a [B,256] goal token")
        if len(content) != 2 or any(x.ndim != 5 or x.shape[:2] != (batch, 4) or x.shape[-1] != 64
                                    for x in content):
            raise ValueError("Expected two chronological [B,4,H,W,64] content grids")
        if valid_past is None:
            valid_past = torch.ones((batch, 3), device=device, dtype=torch.bool)
        elif valid_past.shape != (batch, 3) or valid_past.dtype != torch.bool:
            raise ValueError("valid_past must be boolean [B,3]")
        valid_past = valid_past.to(device)
        if goal_mask is not None:
            if goal_mask.shape != (batch,):
                raise ValueError("goal_mask must have shape [B]")
            valid_past = valid_past & ~goal_mask.to(device=device, dtype=torch.bool)[:, None]
        if ages is None:
            ages = torch.arange(3, 0, -1, device=device)
        else:
            ages = torch.as_tensor(ages, device=device)
            if ages.shape != (3,) or not torch.equal(ages.sort().values, torch.arange(1, 4, device=device)):
                raise ValueError("ages must be a permutation of [3,2,1]")
            ages = ages.long()

        active = valid_past.any(dim=1)
        if not active.any():
            weights = spatial_tokens.new_zeros((batch, 6, 7))
            weights[:, :, 0] = 1
            return {"delta": spatial_tokens.new_zeros((batch, 256)), "weights": weights}
        z = spatial_tokens.masked_fill(~active[:, None, None], 0)
        query = z
        if self.goal_projection is not None:
            g = goal_token.masked_fill(~active[:, None], 0)
            query = query + self.goal_projection(g)[:, None]
        query = self.query_norm(query)
        valid = torch.cat((valid_past, active[:, None]), dim=1)
        reads = [self._read(grid, query, valid, repeat_current or self.variant == "M1")
                 for grid in content]
        # [B,queries,time,scale,channels], still in chronological order.
        reads = torch.stack(reads, dim=3).transpose(1, 2)
        past = reads[:, :, :3]
        if self.variant == "M5":
            reference = difference = torch.zeros_like(past)
        else:
            reference = reads[:, :, -1:].expand_as(past)
            difference = (past - reference).abs()
        times = self.age_embedding(ages - 1)[:, None, :].expand(batch, 6, 3, 2, 8)
        scales = self.scale_embedding.weight.expand(batch, 6, 3, 2, 8)
        inputs = torch.cat((z[:, :, None, None].expand_as(past), reference, past,
                            difference, times, scales), dim=-1)
        logits = self.score(inputs).squeeze(-1).flatten(2)
        allowed = valid_past.repeat_interleave(2, dim=1)[:, None]
        logits = logits.masked_fill(~allowed, -torch.inf)
        logits = torch.cat((torch.zeros_like(logits[:, :, :1]), logits), dim=-1)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        weights = torch.softmax(logits, dim=-1)
        null, history = weights[:, :, :1], weights[:, :, 1:]
        if uniform or self.variant == "M6":
            history = allowed * ((1 - null) / allowed.sum(-1, keepdim=True).clamp_min(1))
        history = history.reshape(batch, 6, 3, 2)
        pooled = (past * history.to(past.dtype).unsqueeze(-1)).sum(dim=2).flatten(2).mean(dim=1)
        delta = self.out_proj(pooled)
        return {"delta": delta,
                "weights": torch.cat((null, history.flip(2).flatten(2)), dim=-1)}
