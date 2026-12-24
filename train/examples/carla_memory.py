"""CARLA integration example and offline replay for an already selected RGB goal.

Run from visualnav/train with python -m examples.carla_memory --help.
The simulator owns frame sampling, ordered-route decisions, stop and control.
"""

import argparse
from pathlib import Path

from PIL import Image
import torch

from vint_train.data.data_utils import resize_and_aspect_crop
from vint_train.inference.rgb_policy import sample_conditioned_actions
from vint_train.inference.route_memory import RouteMemory
from vint_train.models.memory_policy import load_baseline, load_memory


def rgb_tensor(image, model):
    """PIL RGB from CARLA, using the base dataset's crop and resize."""
    tensor = resize_and_aspect_crop(image.convert("RGB"), model._model_config["image_size"])
    return tensor.unsqueeze(0).to(next(model.parameters()).device)


def after_selection(stream, scores, nodes, choice, *, reached=False, num_samples=1,
                    generator=None, **interventions):
    """Inputs refer to a single observed frame. None means no diffusion call.

    Keep the existing route manager's handling of stop, rejection and arrival.
    For goal-free exploration use the original masked policy directly.
    """
    if reached or choice["status"] != "selected":
        return None
    index = nodes.index(choice["selected_subgoal"])
    selected = slice(index, index + 1)
    update = stream.refine(scores["condition"][selected], goal_token=scores["goal_token"][selected],
                           **interventions)
    actions = sample_conditioned_actions(stream.model, update["condition"], stream.model._model_config,
                                         num_samples, generator=generator)
    return dict(update, actions_m=actions[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="Resolved YAML for legacy baseline weights")
    parser.add_argument("--raw", action="store_true", help="Use raw baseline weights instead of EMA")
    parser.add_argument("--memory", type=Path, help="Trained memory weights. Omit for M0")
    parser.add_argument("--frames", type=Path, nargs=4, required=True,
                        help="Already sampled RGB files, oldest to current")
    parser.add_argument("--goal", type=Path, required=True, help="Already selected subgoal RGB")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--remove-age", nargs="+", type=int, choices=[1, 2, 3], default=[])
    parser.add_argument("--repeat-current", action="store_true")
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--ages", type=int, nargs=3, help="Permute 3 2 1 in chronological order")
    args = parser.parse_args(argv)
    model = load_baseline(args.base, args.config, args.device, use_ema=not args.raw)
    memory = load_memory(args.memory, model)
    stream = RouteMemory(model, memory)
    # Relative export indices. For CARLA ticks set frame_id_step on RouteMemory.
    for i, path in enumerate(args.frames):
        with Image.open(path) as image:
            stream.observe(rgb_tensor(image, model), episode_id="replay", frame_id=i * stream.frame_id_step)
    with Image.open(args.goal) as image:
        scores = stream.score(rgb_tensor(image, model))
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    valid = torch.tensor([[age not in args.remove_age for age in (3, 2, 1)]])
    # The provided goal is fixed for this offline comparison. Online, pass the
    # actual node list and the choice returned by the original selector.
    result = after_selection(stream, scores, [0], {"status": "selected", "selected_subgoal": 0},
                             num_samples=args.num_samples, generator=generator, valid_past=valid,
                             uniform=args.uniform, repeat_current=args.repeat_current, ages=args.ages)
    print("Variant", memory.variant if memory is not None else "M0")
    print("Mean null weight", result["weights"][..., 0].mean().item())
    print("First sampled trajectory in meters (forward, left)")
    print(result["actions_m"][0].cpu())


if __name__ == "__main__":
    main()
