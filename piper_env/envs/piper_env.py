"""Gym Interface for PIPER arm — direct CAN bus control with Trac-IK kinematics."""
import os
import copy
import time
import queue
import threading
import importlib
import math
import numpy as np
import gymnasium as gym
import cv2
from datetime import datetime
from collections import OrderedDict
from typing import Dict, Optional
from scipy.spatial.transform import Rotation

from piper_env.utils.rotations import euler_2_quat, quat_2_euler


# --- Robust piper_sdk import ---
try:
    _sdk = importlib.import_module("piper_sdk")
    _PIPER_CLASS = getattr(_sdk, "C_PiperInterface_V2", None)
    if _PIPER_CLASS is None:
        _PIPER_CLASS = getattr(_sdk, "C_PiperInterface", None)
    if _PIPER_CLASS is None:
        raise ImportError("piper_sdk missing C_PiperInterface")
except Exception as e:
    _PIPER_CLASS = None
    _piper_import_error = e

# --- Robust trac_ik import ---
try:
    from trac_ik import TracIK
except ImportError as e:
    TracIK = None
    _tracik_import_error = e


class ImageDisplayer(threading.Thread):
    def __init__(self, queue, name):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True
        self.name = name

    def run(self):
        while True:
            img_array = self.queue.get()
            if img_array is None:
                break
            frame = np.concatenate(
                [cv2.resize(v, (128, 128)) for k, v in img_array.items() if "full" not in k],
                axis=1,
            )
            cv2.imshow(self.name, frame)
            cv2.waitKey(1)


##############################################################################


class DefaultPiperEnvConfig:
    """Default configuration for PiperEnv. Override values for your task."""

    # Hardware
    CAN_NAME: str = "can0"
    URDF_PATH: str = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "piper", "piper.urdf",
    )
    BASE_LINK: str = "base_link"
    TIP_LINK: str = "link6"

    # Cameras: {"cam_name": {"serial_number": "xxx", ...}, ...}
    REALSENSE_CAMERAS: Dict = {}
    IMAGE_CROP: dict = {}

    # Workspace poses (xyz + euler_xyz in radians)
    TARGET_POSE: np.ndarray = np.zeros((6,))
    RESET_POSE: np.ndarray = np.zeros((6,))
    REWARD_THRESHOLD: np.ndarray = np.zeros((6,))
    ABS_POSE_LIMIT_HIGH: np.ndarray = np.zeros((6,))
    ABS_POSE_LIMIT_LOW: np.ndarray = np.zeros((6,))

    # Action scaling: [xyz_scale, rotation_scale, gripper_scale]
    ACTION_SCALE = np.array([0.02, 0.1, 1.0])

    # Control
    RANDOM_RESET: bool = False
    RANDOM_XY_RANGE: float = 0.01
    RANDOM_RZ_RANGE: float = 0.05
    DISPLAY_IMAGE: bool = False
    GRIPPER_SLEEP: float = 0.5
    MAX_EPISODE_LENGTH: int = 100
    JOINT_RESET_PERIOD: int = 0

    # Gripper
    GRIPPER_MAX_WIDTH: float = 0.08  # meters (PIPER gripper stroke)

    # Movement speed for piper_sdk ModeCtrl (10-100)
    MOVEMENT_SPEED: int = 50

    # Command mode: 0x00 = position, 0xAD = fast response
    COMMAND_MODE: int = 0x00


##############################################################################


# Conversion factors (same as PiperMotorsBus)
RAD_TO_DEVICE = 57295.7795  # 1000 * 180 / pi
DEVICE_TO_RAD = 0.001 * (math.pi / 180.0)


class PiperEnv(gym.Env):
    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config: DefaultPiperEnvConfig = None,
    ):
        self.action_scale = config.ACTION_SCALE
        self._TARGET_POSE = config.TARGET_POSE
        self._RESET_POSE = config.RESET_POSE
        self._REWARD_THRESHOLD = config.REWARD_THRESHOLD
        self.config = config
        self.max_episode_length = config.MAX_EPISODE_LENGTH
        self.display_image = config.DISPLAY_IMAGE
        self.gripper_sleep = config.GRIPPER_SLEEP
        self.gripper_max_width = config.GRIPPER_MAX_WIDTH
        self.hz = hz

        # Reset pose in quaternion form: xyz + quat(xyzw)
        self.resetpos = np.concatenate(
            [config.RESET_POSE[:3], euler_2_quat(config.RESET_POSE[3:])]
        )

        self.randomreset = config.RANDOM_RESET
        self.random_xy_range = config.RANDOM_XY_RANGE
        self.random_rz_range = config.RANDOM_RZ_RANGE
        self.joint_reset_cycle = config.JOINT_RESET_PERIOD

        self.save_video = save_video
        if self.save_video:
            self.recording_frames = []

        # Safety bounding box
        self.xyz_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[:3],
            config.ABS_POSE_LIMIT_HIGH[:3],
            dtype=np.float64,
        )
        self.rpy_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[3:],
            config.ABS_POSE_LIMIT_HIGH[3:],
            dtype=np.float64,
        )

        # Action space: 7D [dx, dy, dz, drx, dry, drz, gripper]
        self.action_space = gym.spaces.Box(
            np.ones((7,), dtype=np.float32) * -1,
            np.ones((7,), dtype=np.float32),
        )

        # Observation space (no force/torque for PIPER)
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "gripper_pose": gym.spaces.Box(-1, 1, shape=(1,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {
                        key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8)
                        for key in config.REALSENSE_CAMERAS
                    }
                ),
            }
        )

        self.cycle_count = 0
        self.curr_path_length = 0

        # State variables — quat must be valid unit quaternion (xyzw: [0,0,0,1] = identity)
        self.currpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.nextpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.currvel = np.zeros(6)      # estimated velocity
        self.curr_gripper_pos = np.array([1.0])  # start open
        self.curr_joints = np.zeros(6)  # current joint angles (rad)
        self._prev_pos = None           # for velocity estimation
        self._prev_time = None
        self.fake_env = fake_env

        self.last_gripper_act = time.time()
        self.lastsent = time.time()
        self.terminate = False

        if fake_env:
            self.piper = None
            self.ik_solver = None
            self.cap = None
            return

        # --- Check imports ---
        if _PIPER_CLASS is None:
            raise ImportError(
                "Cannot import C_PiperInterface from 'piper_sdk'. "
                "Install via `pip install piper_sdk` and set LD_LIBRARY_PATH."
            ) from _piper_import_error
        if TracIK is None:
            raise ImportError(
                "Cannot import TracIK. Install pytracik first. "
                "See pytracik/setup_linux.py"
            ) from _tracik_import_error

        # --- Initialize PIPER hardware ---
        self.piper = _PIPER_CLASS(config.CAN_NAME)
        self.piper.ConnectPort()
        time.sleep(0.5)
        while not self.piper.EnablePiper():
            time.sleep(0.01)
        self.piper.MotionCtrl_2(0x01, 0x01, config.MOVEMENT_SPEED, config.COMMAND_MODE)
        time.sleep(0.1)

        # --- Initialize Trac-IK solver ---
        self.ik_solver = TracIK(
            base_link_name=config.BASE_LINK,
            tip_link_name=config.TIP_LINK,
            urdf_path=config.URDF_PATH,
            timeout=0.005,
            epsilon=0.0005,
            solver_type="Speed",
        )
        self._ik_previous_solution = np.zeros(6)

        # Read initial state
        self._update_currpos()

        # --- Initialize cameras ---
        self.cap = None
        if config.REALSENSE_CAMERAS:
            self.init_cameras(config.REALSENSE_CAMERAS)
        if self.display_image and config.REALSENSE_CAMERAS:
            self.img_queue = queue.Queue()
            self.displayer = ImageDisplayer(self.img_queue, "PiperEnv")
            self.displayer.start()

        # --- Keyboard interrupt (ESC to stop episode) ---
        from pynput import keyboard

        def on_press(key):
            if key == keyboard.Key.esc:
                self.terminate = True

        self.listener = keyboard.Listener(on_press=on_press)
        self.listener.start()

        print("Initialized PiperEnv")

    # ---- Kinematics helpers ----

    def _solve_fk(self, joint_angles: np.ndarray) -> np.ndarray:
        """Forward kinematics: joint angles (6,) → [x, y, z, qx, qy, qz, qw]."""
        if self.ik_solver is None:
            return self.currpos.copy()
        position, rotation_matrix = self.ik_solver.fk(joint_angles)
        quat_xyzw = Rotation.from_matrix(rotation_matrix).as_quat()  # [x,y,z,w]
        return np.concatenate([position, quat_xyzw])

    def _solve_ik(
        self, target_pos: np.ndarray, target_quat_xyzw: np.ndarray
    ) -> Optional[np.ndarray]:
        """Inverse kinematics: target pose → joint angles (6,) or None."""
        if self.ik_solver is None:
            return self.curr_joints.copy()
        target_rotmat = Rotation.from_quat(target_quat_xyzw).as_matrix()
        result = self.ik_solver.ik(
            target_pos, target_rotmat, seed_jnt_values=self._ik_previous_solution
        )
        if result is not None:
            self._ik_previous_solution = result.copy()
        return result

    # ---- Safety ----

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip pose to workspace bounding box. pose = [x,y,z,qx,qy,qz,qw]."""
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        euler = Rotation.from_quat(pose[3:]).as_euler("xyz")
        # Handle discontinuity on first euler angle
        sign = np.sign(euler[0])
        euler[0] = sign * np.clip(
            np.abs(euler[0]),
            self.rpy_bounding_box.low[0],
            self.rpy_bounding_box.high[0],
        )
        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()
        return pose

    # ---- Core gym methods ----

    def step(self, action: np.ndarray) -> tuple:
        """Standard gym step function."""
        start_time = time.time()
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Compute target pose
        self.nextpos = self.currpos.copy()
        self.nextpos[:3] += action[:3] * self.action_scale[0]
        self.nextpos[3:] = (
            Rotation.from_rotvec(action[3:6] * self.action_scale[1])
            * Rotation.from_quat(self.currpos[3:])
        ).as_quat()

        gripper_action = action[6] * self.action_scale[2]

        # Send commands
        self._send_gripper_command(gripper_action)
        self._send_pos_command(self.clip_safety_box(self.nextpos))

        self.curr_path_length += 1
        if not self.fake_env:
            dt = time.time() - start_time
            time.sleep(max(0, (1.0 / self.hz) - dt))

        self._update_currpos()
        ob = self._get_obs()
        reward = self.compute_reward(ob)
        done = self.curr_path_length >= self.max_episode_length or reward or self.terminate
        return ob, int(reward), done, False, {"succeed": reward}

    def compute_reward(self, obs) -> bool:
        """Check if current pose is within reward threshold of target."""
        if self.fake_env:
            return self.curr_path_length >= self.max_episode_length
        current_pose = obs["state"]["tcp_pose"]
        current_rot = Rotation.from_quat(current_pose[3:]).as_matrix()
        target_rot = Rotation.from_euler("xyz", self._TARGET_POSE[3:]).as_matrix()
        diff_rot = current_rot.T @ target_rot
        diff_euler = Rotation.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(np.hstack([current_pose[:3] - self._TARGET_POSE[:3], diff_euler]))
        return bool(np.all(delta < self._REWARD_THRESHOLD))

    def reset(self, joint_reset=False, **kwargs):
        self.last_gripper_act = time.time()
        if self.save_video:
            self.save_video_recording()

        self.cycle_count += 1
        if self.joint_reset_cycle != 0 and self.cycle_count % self.joint_reset_cycle == 0:
            self.cycle_count = 0
            joint_reset = True

        self.go_to_reset(joint_reset=joint_reset)
        self.curr_path_length = 0

        self._update_currpos()
        obs = self._get_obs()
        self.terminate = False
        return obs, {"succeed": False}

    def go_to_reset(self, joint_reset=False):
        """Move robot to reset position."""
        if joint_reset:
            print("JOINT RESET")
            self._send_joint_command(np.zeros(6))
            time.sleep(2.0)

        # Compute reset target
        if self.randomreset:
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self.interpolate_move(reset_pose, timeout=1.5)
        else:
            self.interpolate_move(self.resetpos.copy(), timeout=1.5)

        # Open gripper
        self._send_gripper_command(1.0)

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move to goal with linear interpolation in joint space."""
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        steps = max(int(timeout * self.hz), 1)
        self._update_currpos()

        # Solve IK for goal
        goal_joints = self._solve_ik(goal[:3], goal[3:])
        if goal_joints is None:
            print("Warning: IK failed for interpolation goal, skipping move")
            return

        path = np.linspace(self.curr_joints, goal_joints, steps)
        for joints in path:
            self._send_joint_command(joints)
            time.sleep(1.0 / self.hz)
        self._update_currpos()

    # ---- Hardware communication ----

    def _send_pos_command(self, pos: np.ndarray):
        """Send end-effector pose command via IK → joint control."""
        joints = self._solve_ik(pos[:3], pos[3:])
        if joints is not None:
            self._send_joint_command(joints)

    def _send_joint_command(self, joints: np.ndarray):
        """Send joint angles (radians) to PIPER arm."""
        if self.piper is None:
            return
        device_joints = [round(float(j) * RAD_TO_DEVICE) for j in joints]
        self.piper.MotionCtrl_2(
            0x01, 0x01, self.config.MOVEMENT_SPEED, self.config.COMMAND_MODE
        )
        self.piper.JointCtrl(*device_joints)

    def _send_gripper_command(self, pos: float, mode="binary"):
        """Send gripper command. pos in [-1, 1], -1=close, +1=open."""
        if self.piper is None:
            return
        if mode == "binary":
            if (
                pos <= -0.5
                and self.curr_gripper_pos[0] > 0.5
                and (time.time() - self.last_gripper_act > self.gripper_sleep)
            ):
                # Close gripper
                self.piper.GripperCtrl(0, 1000, 0x01, 0)
                self.last_gripper_act = time.time()
                time.sleep(self.gripper_sleep)
            elif (
                pos >= 0.5
                and self.curr_gripper_pos[0] < 0.5
                and (time.time() - self.last_gripper_act > self.gripper_sleep)
            ):
                # Open gripper
                gripper_val = round(self.gripper_max_width * 1e6)
                self.piper.GripperCtrl(gripper_val, 1000, 0x01, 0)
                self.last_gripper_act = time.time()
                time.sleep(self.gripper_sleep)

    def _update_currpos(self):
        """Read current state from PIPER arm via CAN bus."""
        if self.piper is None:
            return

        # Read joint angles
        joint_msg = self.piper.GetArmJointMsgs()
        js = joint_msg.joint_state
        self.curr_joints = np.array([
            js.joint_1 * DEVICE_TO_RAD,
            js.joint_2 * DEVICE_TO_RAD,
            js.joint_3 * DEVICE_TO_RAD,
            js.joint_4 * DEVICE_TO_RAD,
            js.joint_5 * DEVICE_TO_RAD,
            js.joint_6 * DEVICE_TO_RAD,
        ])

        # FK to get TCP pose [x,y,z,qx,qy,qz,qw]
        self.currpos = self._solve_fk(self.curr_joints)

        # Estimate velocity via finite difference
        now = time.time()
        if self._prev_pos is not None and self._prev_time is not None:
            dt = now - self._prev_time
            if dt > 0:
                pos_delta = self.currpos[:3] - self._prev_pos[:3]
                rot_curr = Rotation.from_quat(self.currpos[3:])
                rot_prev = Rotation.from_quat(self._prev_pos[3:])
                rot_delta = rot_curr * rot_prev.inv()
                rotvec_delta = rot_delta.as_rotvec()
                self.currvel = np.concatenate([pos_delta / dt, rotvec_delta / dt])
            else:
                self.currvel = np.zeros(6)
        else:
            self.currvel = np.zeros(6)
        self._prev_pos = self.currpos.copy()
        self._prev_time = now

        # Read gripper state
        gripper_msg = self.piper.GetArmGripperMsgs()
        gripper_angle = gripper_msg.gripper_state.grippers_angle / 100000.0
        # Normalize to [-1, 1]: 0m → -1 (closed), max_width → +1 (open)
        self.curr_gripper_pos = np.array(
            [gripper_angle / self.gripper_max_width * 2.0 - 1.0]
        )
        self.curr_gripper_pos = np.clip(self.curr_gripper_pos, -1.0, 1.0)

    def _get_obs(self) -> dict:
        images = self.get_im() if self.cap else {}
        state_observation = {
            "tcp_pose": self.currpos,
            "tcp_vel": self.currvel,
            "gripper_pose": self.curr_gripper_pos,
        }
        return copy.deepcopy(dict(images=images, state=state_observation))

    # ---- Camera methods ----

    def get_im(self) -> Dict[str, np.ndarray]:
        """Get images from the realsense cameras."""
        images = {}
        display_images = {}
        full_res_images = {}
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                cropped_rgb = (
                    self.config.IMAGE_CROP[key](rgb)
                    if key in self.config.IMAGE_CROP
                    else rgb
                )
                resized = cv2.resize(
                    cropped_rgb, self.observation_space["images"][key].shape[:2][::-1]
                )
                images[key] = resized[..., ::-1]
                display_images[key] = resized
                display_images[key + "_full"] = cropped_rgb
                full_res_images[key] = copy.deepcopy(cropped_rgb)
            except queue.Empty:
                input(
                    f"{key} camera frozen. Check connect, then press enter to relaunch..."
                )
                cap.close()
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        if self.save_video:
            self.recording_frames.append(full_res_images)
        if self.display_image:
            self.img_queue.put(display_images)
        return images

    def init_cameras(self, name_serial_dict=None):
        """Init cameras from config dict.

        Each entry in name_serial_dict can be:
          - {"camera_id": 0, ...}  → uses OpenCV CVCapture
          - {"serial_number": "xxx", ...}  → uses RealSense RSCapture
        """
        from piper_env.camera.video_capture import VideoCapture

        if self.cap is not None:
            self.close_cameras()
        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            if "camera_id" in kwargs:
                from piper_env.camera.cv_capture import CVCapture
                cap = VideoCapture(CVCapture(name=cam_name, **kwargs))
            else:
                from piper_env.camera.rs_capture import RSCapture
                cap = VideoCapture(RSCapture(name=cam_name, **kwargs))
            self.cap[cam_name] = cap

    def close_cameras(self):
        """Close all cameras."""
        try:
            for cap in self.cap.values():
                cap.close()
        except Exception as e:
            print(f"Failed to close cameras: {e}")

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists("./videos"):
                    os.makedirs("./videos")
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                for camera_key in self.recording_frames[0].keys():
                    video_path = f"./videos/piper_{camera_key}_{timestamp}.mp4"
                    first_frame = self.recording_frames[0][camera_key]
                    height, width = first_frame.shape[:2]
                    writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10,
                        (width, height),
                    )
                    for frame_dict in self.recording_frames:
                        writer.write(frame_dict[camera_key])
                    writer.release()
                    print(f"Saved video: {video_path}")
            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    def close(self):
        """Clean shutdown — move arm to reset pose, then release resources."""
        if self.piper is not None:
            try:
                print("Moving to reset pose before shutdown...")
                self.go_to_reset(joint_reset=False)
                print("Reset complete.")
            except Exception as e:
                print(f"Warning: failed to move to reset pose: {e}")
        if hasattr(self, "listener"):
            self.listener.stop()
        if self.cap:
            self.close_cameras()
        if self.display_image and hasattr(self, "img_queue"):
            self.img_queue.put(None)
            cv2.destroyAllWindows()
            self.displayer.join()
