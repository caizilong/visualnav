"""Per-route RGB feature cache. Neither candidate scoring nor sampling advances it."""

from collections import deque

import torch

from vint_train.inference.rgb_policy import score_conditions
from vint_train.models.action_codec import normalize_rgb
from vint_train.models.memory_policy import apply_memory, condition_goals, encode_frames


class RouteMemory:
    """One instance per camera/route. Feed only frames sampled by the base policy.

    frame_id uses the export frame numbering by default. For simulator frame
    IDs, set frame_id_step to the measured tick interval between policy inputs.
    A gap starts a fresh window. Signal teleports explicitly with reset().
    """

    def __init__(self, model, memory=None, *, frame_id_step=None):
        self.model, self.memory = model, memory
        self.frame_id_step = (model._model_config["observation_stride"]
                              if frame_id_step is None else frame_id_step)
        if type(self.frame_id_step) is not int or self.frame_id_step < 1:
            raise ValueError("frame_id_step must be a positive integer")
        self.reset()

    def reset(self):
        self._frames = deque(maxlen=4)
        self.episode_id = self.frame_id = None
        self._current = self._spatial = None

    @property
    def ready(self):
        """The full four-frame baseline window is available."""
        return len(self._frames) == 4

    @torch.no_grad()
    def observe(self, rgb, *, episode_id, frame_id):
        """Write one [1,3,H,W] frame. Ignore retransmissions and out-of-order input."""
        if self.model.training or (self.memory is not None and self.memory.training):
            raise ValueError("Use eval() for both networks before caching projected features")
        if episode_id is None or type(frame_id) is not int:
            raise ValueError("Each sampled frame needs an episode id and an integer frame id")
        if self.episode_id != episode_id:
            self.reset()
        if self.frame_id is not None:
            if frame_id <= self.frame_id:
                return False
            if frame_id - self.frame_id != self.frame_id_step:
                self.reset()
        w, h = self.model._model_config["image_size"]
        if rgb.shape != (1, 3, h, w):
            raise ValueError(f"Expected preprocessed RGB [1,3,{h},{w}]")
        fine, coarse, global_token = encode_frames(self.model, rgb)
        content = None
        if self.memory is not None:
            content = self.memory.project(fine[:, None], coarse[:, None])
        self._spatial = self.model.vision_encoder.spatial_bottleneck.encode(coarse)
        self._frames.append((global_token, content))
        self._current = rgb.clone()
        self.episode_id, self.frame_id = episode_id, frame_id
        return True

    @torch.no_grad()
    def score(self, goals, temperature=1.):
        """Score any group of candidate images using one shared observation."""
        if not self.ready:
            raise RuntimeError("Wait for a full four-frame baseline window")
        observations = torch.stack([x[0] for x in self._frames], dim=1)
        pairs = condition_goals(self.model, self._current, observations, self._spatial, goals)
        scores = score_conditions(self.model, pairs["condition"], temperature)
        scores["goal_token"] = pairs["goal_token"]
        return scores

    @torch.no_grad()
    def refine(self, condition, *, goal_token=None, goal_image=None, valid_past=None,
               goal_masked=False, **interventions):
        """Call once with the selected [1,256] condition from this decision.

        The caller may supply its own condition and [1,3,H,W] goal image if
        retaining an existing scoring loop. No goal means no memory update.
        """
        if condition.shape != (1, 256):
            raise ValueError("Pass exactly one selected subgoal's condition")
        if (self.memory is None or goal_masked or len(self._frames) < 2
                or (goal_image is None and goal_token is None)):
            return apply_memory(None, {"condition": condition})
        if goal_token is None:
            goal_token = self.model.vision_encoder.encode_goal_token(
                normalize_rgb(self._current), normalize_rgb(goal_image))
        # Keep the existing global branch's startup policy. Only the local
        # memory uses this left padding, with explicit invalid slots.
        missing = 4 - len(self._frames)
        valid = torch.arange(3, device=condition.device)[None] >= missing
        if valid_past is not None:
            if valid_past.shape != (1, 3) or valid_past.dtype != torch.bool:
                raise ValueError("valid_past must be boolean [1,3]")
            valid = valid & valid_past.to(condition.device)
        grids = [x[1] for x in self._frames]
        grids = [grids[0]] * missing + grids
        content = tuple(torch.cat(level, dim=1) for level in zip(*grids))
        encoded = {"condition": condition, "goal_token": goal_token,
                   "spatial_tokens": self._spatial, "content": content}
        return apply_memory(self.memory, encoded, valid, **interventions)
