"""
PIPER arm HIL-SERL training configuration.

Usage (from hil-serl/examples/ directory):
    # Terminal 1 — Learner (GPU)
    python train_rlpd.py --exp_name piper_task --learner \
        --demo_path ../../demo_data/YOUR_DEMO.pkl \
        --checkpoint_path ./piper_ckpt

    # Terminal 2 — Actor (robot arm)
    python train_rlpd.py --exp_name piper_task --actor --ip localhost
"""
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

from piper_env.envs.piper_env import PiperEnv, DefaultPiperEnvConfig
from piper_env.envs.wrappers import (
    Quat2EulerWrapper,
    GamepadIntervention,
    GripperCloseEnv,
    MultiCameraBinaryRewardClassifierWrapper,
)
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig


##############################################################################
# ===== 环境配置: 修改这里适配你的任务 =====
##############################################################################

class EnvConfig(DefaultPiperEnvConfig):
    """PIPER arm environment parameters — customize for your task."""

    CAN_NAME = "can0"

    # Cameras: key → OpenCV cam_id or RealSense serial
    # Example with one OpenCV camera:
    REALSENSE_CAMERAS = {
        "front": {"camera_id": 0, "dim": (640, 480), "fps": 30},
    }
    IMAGE_CROP = {}  # optional: {"front": lambda img: img[y1:y2, x1:x2]}

    # Workspace poses (xyz + euler_xyz in radians)
    # 零位 FK: xyz≈[0.056, 0, 0.213], euler≈[0, 1.484, 0]
    RESET_POSE = np.array([0.0561, 0.0, 0.2132, 0.0, 1.484, 0.0])
    TARGET_POSE = np.array([0.20, 0.0, 0.25, 0.0, 1.484, 0.0])
    REWARD_THRESHOLD = np.array([0.02, 0.02, 0.02, 0.2, 0.2, 0.2])
    ABS_POSE_LIMIT_LOW = np.array([0.0, -0.3, 0.05, -1.0, 0.5, -1.0])
    ABS_POSE_LIMIT_HIGH = np.array([0.40, 0.3, 0.50, 1.0, 2.5, 1.0])

    ACTION_SCALE = np.array([0.02, 0.1, 1.0])
    MOVEMENT_SPEED = 50
    GRIPPER_SLEEP = 0.5
    MAX_EPISODE_LENGTH = 200
    JOINT_RESET_PERIOD = 10
    DISPLAY_IMAGE = True


##############################################################################
# ===== 训练配置 =====
##############################################################################

class TrainConfig(DefaultTrainingConfig):
    """PIPER SAC training hyperparameters."""

    # Camera keys (must match EnvConfig.REALSENSE_CAMERAS keys)
    image_keys = ["front"]
    classifier_keys = ["front"]

    # Proprioception keys (PIPER has NO force/torque sensor)
    proprio_keys = ["tcp_pose", "tcp_vel", "gripper_pose"]

    # Training parameters
    batch_size = 256
    max_traj_length = 200
    discount = 0.97
    max_steps = 200000
    replay_buffer_capacity = 200000
    training_starts = 200
    steps_per_update = 50
    buffer_period = 1000
    checkpoint_period = 5000

    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"  # learn gripper from demos

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        """Build environment with full wrapper chain."""
        env = PiperEnv(
            hz=10,
            fake_env=fake_env,
            save_video=save_video,
            config=EnvConfig(),
        )

        # Intervention wrapper (only on real robot, not learner's fake env)
        if not fake_env:
            env = GamepadIntervention(env)

        # Observation wrappers
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

        # Reward classifier (optional, for automatic success detection)
        classifier_path = os.path.abspath("classifier_ckpt/")
        if classifier and os.path.exists(classifier_path):
            clf = load_classifier_func(
                key=jax.random.PRNGKey(0),
                sample=env.observation_space.sample(),
                image_keys=self.classifier_keys,
                checkpoint_path=classifier_path,
            )

            def reward_func(obs):
                sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
                logit = clf(obs)
                if hasattr(logit, 'ndim') and logit.ndim > 0:
                    logit = logit[0]
                return int(sigmoid(logit) > 0.85)

            env = MultiCameraBinaryRewardClassifierWrapper(env, reward_func)
        elif classifier:
            print("\033[93m[WARN] No classifier checkpoint at "
                  f"{classifier_path}, skipping reward classifier. "
                  "Reward from env/human only.\033[0m")

        return env
