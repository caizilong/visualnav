import numpy as np
import os
import pickle
import yaml
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
import tqdm
import lmdb
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from vint_train.data.data_utils import (
    img_path_to_data,
    calculate_sin_cos,
    get_data_path,
    to_local_coords,
    IMAGE_ASPECT_RATIO,
)
from vint_train.data.image_preprocessing import validate_image_preprocessing
from vint_train.data.trajectory_regions import local_visit_positions


# Increment when the cached image preprocessing changes.
IMAGE_CACHE_VERSION = 1
IMAGE_CACHE_BATCH_SIZE = 256
IMAGE_CACHE_METADATA_KEY = b"__fp32_image_cache_metadata__"


class VisitationSample(NamedTuple):
    """Opt-in spatial labels. The seven original action fields keep their indices."""
    obs_image: torch.Tensor
    goal_image: torch.Tensor
    actions: torch.Tensor
    distance: torch.Tensor
    goal_position: torch.Tensor
    dataset_index: torch.Tensor
    action_mask: torch.Tensor
    visit_xy_m: torch.Tensor
    visit_complete: torch.Tensor


class ViNT_Dataset(Dataset):
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        waypoint_spacing: int,
        min_dist_cat: int,
        max_dist_cat: int,
        min_action_distance: int,
        max_action_distance: int,
        negative_mining: bool,
        len_traj_pred: int,
        learn_angle: bool,
        context_size: int,
        context_type: str = "temporal",
        end_slack: int = 0,
        goals_per_obs: int = 1,
        normalize: bool = True,
        obs_type: str = "image",
        goal_type: str = "image",
        dataset_config: Optional[Dict] = None,
        dataset_index: Optional[int] = None,
        image_preprocessing: Optional[str] = None,
        visitation_horizon_steps: Optional[int] = None,
    ):
        """
        Main ViNT dataset class

        Args:
            data_folder (string): Directory with all the image data
            data_split_folder (string): Directory with filepaths.txt, a list of all trajectory names in the dataset split that are each seperated by a newline
            dataset_name (string): Name of the dataset [recon, go_stanford, scand, tartandrive, etc.]
            waypoint_spacing (int): Spacing between waypoints
            min_dist_cat (int): Minimum distance category to use
            max_dist_cat (int): Maximum distance category to use
            negative_mining (bool): Whether to use negative mining from the ViNG paper (Shah et al.) (https://arxiv.org/abs/2012.09812)
            len_traj_pred (int): Length of trajectory of waypoints to predict if this is an action dataset
            visitation_horizon_steps (int): Optional separate label length, in waypoints. Does not change the action index.
            learn_angle (bool): Whether to learn the yaw of the robot at each predicted waypoint if this is an action dataset
            context_size (int): Number of previous observations to use as context
            context_type (str): Whether to use temporal, randomized, or randomized temporal context
            end_slack (int): Number of timesteps to ignore at the end of the trajectory
            goals_per_obs (int): Number of goals to sample per observation
            normalize (bool): Whether to normalize the distances or actions
            goal_type (str): What data type to use for the goal. The only one supported is "image" for now.
        """
        self.data_folder = data_folder
        self.data_split_folder = data_split_folder
        self.dataset_name = dataset_name
        
        traj_names_file = os.path.join(data_split_folder, "traj_names.txt")
        with open(traj_names_file, "r") as f:
            file_lines = f.read()
            self.traj_names = file_lines.split("\n")
        if "" in self.traj_names:
            self.traj_names.remove("")

        self.image_size = image_size
        self.image_preprocessing = validate_image_preprocessing(image_preprocessing)
        if not isinstance(waypoint_spacing, int) or waypoint_spacing < 1:
            raise ValueError("waypoint_spacing must be a positive integer")
        if not isinstance(goals_per_obs, int) or goals_per_obs < 1:
            raise ValueError("goals_per_obs must be a positive integer")
        self.waypoint_spacing = waypoint_spacing
        # Distance labels and goal offsets are measured in waypoints, not frames.
        self.distance_categories = list(range(min_dist_cat, max_dist_cat + 1))
        self.min_dist_cat = self.distance_categories[0]
        self.max_dist_cat = self.distance_categories[-1]
        self.negative_mining = negative_mining
        if self.negative_mining:
            self.distance_categories.append(-1)
        self.len_traj_pred = len_traj_pred
        if visitation_horizon_steps is not None and (
                type(visitation_horizon_steps) is not int or visitation_horizon_steps < 1):
            raise ValueError("visitation_horizon_steps must be a positive integer")
        self.visitation_horizon_steps = visitation_horizon_steps
        self.learn_angle = learn_angle

        self.min_action_distance = min_action_distance
        self.max_action_distance = max_action_distance

        self.context_size = context_size
        assert context_type in {
            "temporal",
            "randomized",
            "randomized_temporal",
        }, "context_type must be one of temporal, randomized, randomized_temporal"
        self.context_type = context_type
        self.end_slack = end_slack
        self.goals_per_obs = goals_per_obs
        self.normalize = normalize
        self.obs_type = obs_type
        self.goal_type = goal_type

        # load data/data_config.yaml
        with open(
            os.path.join(os.path.dirname(__file__), "data_config.yaml"), "r"
        ) as f:
            all_data_config = yaml.safe_load(f)
        if dataset_config is None and self.dataset_name not in all_data_config:
            raise ValueError(f"Dataset {self.dataset_name} not found in data_config.yaml")
        dataset_names = list(all_data_config.keys())
        dataset_names.sort()
        # use this index to retrieve the dataset name from the data_config.yaml
        self.dataset_index = (dataset_names.index(self.dataset_name) if dataset_index is None else dataset_index)
        self.data_config = all_data_config[self.dataset_name] if dataset_config is None else dict(dataset_config)
        self.trajectory_cache = {}
        cache_identity = os.path.abspath(data_folder) + "\n" + "\n".join(self.traj_names)
        if self.image_preprocessing is not None:
            cache_identity += "\nimage_preprocessing=" + self.image_preprocessing
        self._cache_id = hashlib.sha256(cache_identity.encode()).hexdigest()[:12]
        self._load_index()
        self._build_caches()
        
        if self.learn_angle:
            self.num_action_params = 3
        else:
            self.num_action_params = 2

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_image_cache"] = None
        return state
    
    def __setstate__(self, state):
        self.__dict__ = state
        self._build_caches()

    def _build_caches(self, use_tqdm: bool = True):
        """Cache cropped/resized CHW FP32 pixels, before ImageNet normalization."""
        width, height = self.image_size
        # Memory and action training can reuse one fisheye cache when they
        # select the same split directory, RGB root, ordered routes and size.
        namespace = self.image_preprocessing or self.dataset_name
        cache_filename = os.path.join(
            self.data_split_folder,
            f"dataset_{namespace}_{self._cache_id}"
            f"_fp32_v{IMAGE_CACHE_VERSION}_{width}x{height}.lmdb",
        )
        self._image_cache_path = cache_filename
        metadata = {
            "version": IMAGE_CACHE_VERSION,
            "dtype": "<f4",
            "shape": [3, height, width],
            "aspect_ratio": IMAGE_ASPECT_RATIO,
            "resize": "PIL_BICUBIC",
            "scale": "0_to_1",
            "num_images": len(self.goals_index),
        }
        if self.image_preprocessing is not None:
            metadata["image_preprocessing"] = self.image_preprocessing

        # Load all the trajectories into memory. These should already be loaded, but just in case.
        for traj_name in self.traj_names:
            self._get_trajectory(traj_name)

        complete = False
        if os.path.exists(cache_filename):
            with lmdb.open(cache_filename, readonly=True) as image_cache:
                with image_cache.begin() as txn:
                    saved = txn.get(IMAGE_CACHE_METADATA_KEY)
                    if saved is not None:
                        if json.loads(saved) != metadata:
                            raise ValueError(f"FP32 image cache metadata mismatch: {cache_filename}")
                        if txn.stat()["entries"] != metadata["num_images"] + 1:
                            raise RuntimeError(f"Incomplete FP32 image cache: {cache_filename}")
                        complete = True

        if not complete:
            total_bytes = len(self.goals_index) * 3 * height * width * 4
            print(f"Preparing FP32 image cache: {cache_filename} "
                  f"({len(self.goals_index)} images, {total_bytes / 2**30:.2f} GiB pixels)")
            # Bounded transactions avoid retaining an entire dataset's FP32
            # pixels in one transaction. Interrupted builds resume committed chunks.
            # Only parallelize image decoding. All LMDB access remains on the
            # calling thread, with the original key order and bounded batches.
            def decode(path):
                image = img_path_to_data(path, self.image_size, image_preprocessing=self.image_preprocessing)
                if tuple(image.shape) != tuple(metadata["shape"]):
                    raise ValueError(f"Expected RGB image {metadata['shape']}, got {tuple(image.shape)}: {path}")
                return np.asarray(image.numpy(), dtype="<f4", order="C").tobytes()

            threads = int(os.environ.get("NOMAD_CACHE_THREADS", "1"))
            pool = ThreadPoolExecutor(threads) if threads > 1 else nullcontext()
            with pool as executor, lmdb.open(cache_filename, map_size=2**40) as image_cache:
                starts = range(0, len(self.goals_index), IMAGE_CACHE_BATCH_SIZE)
                for start in tqdm.tqdm(
                    starts, disable=not use_tqdm, dynamic_ncols=True,
                    desc=f"Caching FP32 images for {self.dataset_name}",
                ):
                    batch = self.goals_index[start:start + IMAGE_CACHE_BATCH_SIZE]
                    with image_cache.begin(write=True) as txn:
                        paths = [get_data_path(self.data_folder, name, t) for name, t in batch]
                        missing = [p for p in paths if txn.get(p.encode()) is None]
                        pixels = (executor.map if executor else map)(decode, missing)
                        for path, buf in zip(missing, pixels):
                            txn.put(path.encode(), buf)
                with image_cache.begin(write=True) as txn:
                    if txn.stat()["entries"] != metadata["num_images"]:
                        raise RuntimeError(f"FP32 image cache image count mismatch: {cache_filename}")
                    # Only a completed cache has metadata; directory existence
                    # alone must not make an interrupted build look complete.
                    txn.put(IMAGE_CACHE_METADATA_KEY, json.dumps(metadata, sort_keys=True).encode())

        # Reopen the cache file in read-only mode
        self._image_cache: lmdb.Environment = lmdb.open(cache_filename, readonly=True)

    def _build_index(self, use_tqdm: bool = False):
        """
        Build an index consisting of tuples (trajectory name, time, max goal distance)
        """
        samples_index = []
        goals_index = []

        for traj_name in tqdm.tqdm(self.traj_names, disable=not use_tqdm, dynamic_ncols=True):
            traj_data = self._get_trajectory(traj_name)
            traj_len = len(traj_data["position"])

            for goal_time in range(0, traj_len):
                goals_index.append((traj_name, goal_time))

            begin_time = self.context_size * self.waypoint_spacing
            end_time = traj_len - self.end_slack - self.len_traj_pred * self.waypoint_spacing
            for curr_time in range(begin_time, end_time):
                max_goal_distance = min(
                    self.max_dist_cat,
                    (traj_len - curr_time - 1) // self.waypoint_spacing,
                )
                samples_index.append((traj_name, curr_time, max_goal_distance))

        return samples_index, goals_index

    def _sample_goal(self, trajectory_name, curr_time, max_goal_dist):
        """
        Sample a goal from the future in the same trajectory.
        Returns: (trajectory_name, goal_time, goal_is_negative)
        """
        goal_offset = np.random.randint(0, max_goal_dist + 1)
        if goal_offset == 0 and self.negative_mining:
            trajectory_name, goal_time = self._sample_negative()
            return trajectory_name, goal_time, True
        else:
            goal_time = curr_time + int(goal_offset * self.waypoint_spacing)
            return trajectory_name, goal_time, False

    def _sample_negative(self):
        """
        Sample a goal from a (likely) different trajectory.
        """
        return self.goals_index[np.random.randint(0, len(self.goals_index))]

    def _load_index(self) -> None:
        """
        Generates a list of tuples of (obs_traj_name, goal_traj_name, obs_time, goal_time) for each observation in the dataset
        """
        index_to_data_path = os.path.join(
            self.data_split_folder,
            f"dataset_v2_{self._cache_id}_dist_{self.min_dist_cat}_to_{self.max_dist_cat}"
            f"_context_{self.context_type}_n{self.context_size}_slack_{self.end_slack}"
            f"_spacing_{self.waypoint_spacing}_horizon_{self.len_traj_pred}.pkl",
        )
        try:
            # load the index_to_data if it already exists (to save time)
            with open(index_to_data_path, "rb") as f:
                self.index_to_data, self.goals_index = pickle.load(f)
        except (FileNotFoundError, EOFError, pickle.UnpicklingError):
            # if the index_to_data file doesn't exist, create it
            self.index_to_data, self.goals_index = self._build_index()
            with open(index_to_data_path, "wb") as f:
                pickle.dump((self.index_to_data, self.goals_index), f)

    def _load_image(self, trajectory_name, time):
        image_path = get_data_path(self.data_folder, trajectory_name, time)
        return self.cached_image(image_path)

    def cached_image(self, image_path):
        """Share pre-normalization pixels with relation samples in the same split."""
        with self._image_cache.begin() as txn:
            image_buffer = txn.get(os.fspath(image_path).encode())
        if image_buffer is None:
            raise FileNotFoundError(f"Image missing from FP32 cache: {image_path}")
        width, height = self.image_size
        expected_bytes = 3 * height * width * 4
        if len(image_buffer) != expected_bytes:
            raise RuntimeError(f"Invalid FP32 cache entry for {image_path}: "
                               f"{len(image_buffer)} bytes, expected {expected_bytes}")
        # A writable copy keeps returned tensors independent of LMDB/bytes and
        # permits callers to transform them without altering future reads.
        pixels = np.frombuffer(image_buffer, dtype="<f4").reshape(3, height, width).copy()
        return torch.from_numpy(pixels)

    def _compute_actions(self, traj_data, curr_time, goal_time):
        end = curr_time + self.len_traj_pred * self.waypoint_spacing + 1
        window = slice(curr_time, end, self.waypoint_spacing)
        yaw = np.stack(traj_data["yaw"][window]).astype(np.float64, copy=False).reshape(-1)
        positions = np.asarray(traj_data["position"][window], dtype=np.float64)
        if positions.shape != (self.len_traj_pred + 1, 2) or len(yaw) != len(positions):
            raise ValueError(f"Incomplete action window at frame {curr_time}")

        actions = to_local_coords(positions[1:], positions[0], yaw[0])
        # A mined negative has no goal position in this trajectory's frame.
        if goal_time is None:
            goal_pos = np.zeros(2)
        else:
            goal = np.asarray(traj_data["position"][goal_time], dtype=np.float64)
            goal_pos = to_local_coords(goal, positions[0], yaw[0])

        if self.learn_angle:
            yaw = yaw[1:] - yaw[0]
            actions = np.concatenate([actions, yaw[:, None]], axis=-1)

        if self.normalize:
            scale = self.data_config["metric_waypoint_spacing"] * self.waypoint_spacing
            actions[:, :2] /= scale
            goal_pos /= scale

        return actions, goal_pos

    def _visit_window(self, trajectory, time):
        """Read only this segment's positions and the anchor yaw, never future RGB."""
        steps = self.visitation_horizon_steps
        end = time + steps * self.waypoint_spacing
        positions = trajectory["position"]
        if end >= len(positions) - self.end_slack:
            # Preserve the shorter action window, but mask all spatial targets.
            return torch.zeros((steps, 2), dtype=torch.float64), torch.tensor(False)
        xy = np.asarray(positions[time:end + 1:self.waypoint_spacing], dtype=np.float64)
        yaw = np.asarray(trajectory["yaw"][time], dtype=np.float64).item()
        local = local_visit_positions(xy[1:] - xy[0], yaw)
        return torch.from_numpy(local), torch.tensor(True)
    
    def _get_trajectory(self, trajectory_name):
        if trajectory_name in self.trajectory_cache:
            return self.trajectory_cache[trajectory_name]
        else:
            with open(os.path.join(self.data_folder, trajectory_name, "traj_data.pkl"), "rb") as f:
                traj_data = pickle.load(f)
            self.trajectory_cache[trajectory_name] = traj_data
            return traj_data

    def __len__(self) -> int:
        return len(self.index_to_data) * self.goals_per_obs

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, ...]:
        """Return the seven ordinary ViNT tensors or an opt-in VisitationSample.

        Only the sampled goal and the context ending at curr_time are decoded.
        Auxiliary future positions are labels in meters, separate from the
        normalized len_traj_pred action positions.
        """
        # Repeated observations independently sample a new goal on each access.
        f_curr, curr_time, max_goal_dist = self.index_to_data[i // self.goals_per_obs]
        f_goal, goal_time, goal_is_negative = self._sample_goal(f_curr, curr_time, max_goal_dist)

        # Load images
        context = []
        if self.context_type == "temporal":
            # sample the last self.context_size times from interval [0, curr_time)
            context_times = list(
                range(
                    curr_time + -self.context_size * self.waypoint_spacing,
                    curr_time + 1,
                    self.waypoint_spacing,
                )
            )
            context = [(f_curr, t) for t in context_times]
        else:
            raise ValueError(f"Invalid context type {self.context_type}")

        obs_image = torch.cat([
            self._load_image(f, t) for f, t in context
        ])

        # Load goal image
        goal_image = self._load_image(f_goal, goal_time)

        trajectory = self._get_trajectory(f_curr)
        actions, goal_pos = self._compute_actions(trajectory, curr_time, None if goal_is_negative else goal_time)
        if goal_is_negative:
            distance = self.max_dist_cat
        else:
            distance = (goal_time - curr_time) // self.waypoint_spacing
        
        actions_torch = torch.as_tensor(actions, dtype=torch.float32)
        if self.learn_angle:
            actions_torch = calculate_sin_cos(actions_torch)
        
        action_mask = not goal_is_negative and self.min_action_distance < distance < self.max_action_distance

        sample = (
            torch.as_tensor(obs_image, dtype=torch.float32),
            torch.as_tensor(goal_image, dtype=torch.float32),
            actions_torch,
            torch.as_tensor(distance, dtype=torch.int64),
            torch.as_tensor(goal_pos, dtype=torch.float32),
            torch.as_tensor(self.dataset_index, dtype=torch.int64),
            torch.as_tensor(action_mask, dtype=torch.float32),
        )
        if self.visitation_horizon_steps is None:
            return sample
        return VisitationSample(*sample, *self._visit_window(trajectory, curr_time))
