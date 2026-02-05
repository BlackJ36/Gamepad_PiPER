"""Environment wrappers for PIPER HIL-SERL."""
import os
import sys
import struct
import array
import fcntl
import time
import numpy as np
import gymnasium as gym
from gymnasium import Env, spaces
from gymnasium.spaces import Box
from scipy.spatial.transform import Rotation as R
from typing import List

sigmoid = lambda x: 1 / (1 + np.exp(-x))


# ---- Linux Joystick API (/dev/input/js*) ----

_JS_EVENT_BUTTON = 0x01
_JS_EVENT_AXIS = 0x02
_JS_EVENT_INIT = 0x80


class LinuxJoystick:
    """Direct Linux joystick reader — no pygame/display dependency.

    Reads from /dev/input/jsN using the Linux joystick API.
    Button presses are buffered so quick press+release between reads
    is never lost.
    """

    def __init__(self, device="/dev/input/js0"):
        self.fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)

        # Get joystick name
        buf = array.array("B", [0] * 64)
        fcntl.ioctl(self.fd, 0x80406A13, buf)  # JSIOCGNAME(64)
        self.name = buf.tobytes().decode("utf-8").rstrip("\x00")

        # Get axis / button counts
        buf1 = array.array("B", [0])
        fcntl.ioctl(self.fd, 0x80016A11, buf1)  # JSIOCGAXES
        self.num_axes = buf1[0]
        fcntl.ioctl(self.fd, 0x80016A12, buf1)  # JSIOCGBUTTONS
        self.num_buttons = buf1[0]

        self.axes = [0.0] * self.num_axes
        self.buttons = [0] * self.num_buttons
        self._pressed_buf = set()  # buffered press events (survives quick release)

    def update(self):
        """Drain all pending events and update axes/buttons."""
        while True:
            try:
                data = os.read(self.fd, 8)
                _ts, value, etype, number = struct.unpack("IhBB", data)
                etype &= ~_JS_EVENT_INIT
                if etype == _JS_EVENT_AXIS and number < self.num_axes:
                    self.axes[number] = value / 32767.0
                elif etype == _JS_EVENT_BUTTON and number < self.num_buttons:
                    self.buttons[number] = value
                    if value:
                        self._pressed_buf.add(number)
            except OSError:
                break

    def consume_press(self, btn_id: int) -> bool:
        """Return True if btn_id was pressed since last consume, then clear."""
        if btn_id in self._pressed_buf:
            self._pressed_buf.discard(btn_id)
            return True
        return False

    def close(self):
        os.close(self.fd)


# ---- GamepadIntervention: wraps original GamepadBase for HIL-SERL ----


class GamepadIntervention(gym.ActionWrapper):
    """Gamepad-based human intervention for HIL-SERL.

    Uses LinuxJoystick (/dev/input/js*) for direct gamepad reading,
    bypassing pygame to avoid OpenCV Qt event loop conflicts.

    When the human provides input via the gamepad, the policy action is
    overridden and info["intervene_action"] is set for the learning algorithm.

    按键映射:
        A / B / X    → HIL-SERL 标记 (成功 / 失败 / 终止episode)
        LB / RB      → 减速 / 加速 (4档: 25% 50% 75% 100%)
        Start        → 切换 位姿/关节 模式
        LT / RT      → 夹爪 关闭 / 打开
    """

    # Linux 手柄按钮映射 (Xbox-compatible layout)
    BUTTON_A = 0
    BUTTON_B = 1
    BUTTON_X = 2
    BUTTON_Y = 3
    BUTTON_LB = 4
    BUTTON_RB = 5
    BUTTON_BACK = 6
    BUTTON_START = 7

    # Linux 手柄轴映射
    AXIS_LEFT_X = 0
    AXIS_LEFT_Y = 1
    AXIS_LT = 2
    AXIS_RIGHT_X = 3
    AXIS_RIGHT_Y = 4
    AXIS_RT = 5
    AXIS_DPAD_X = 6
    AXIS_DPAD_Y = 7

    # Speed factors (matches GamepadBase)
    SPEED_FACTORS = [0.25, 0.5, 0.75, 1.0]

    # Joint mode step size (radians per stick-full-deflection per step)
    JOINT_STEP = 0.05

    def __init__(self, env, device="/dev/input/js0"):
        super().__init__(env)

        self.gripper_enabled = True
        if self.action_space.shape == (6,):
            self.gripper_enabled = False

        # Use LinuxJoystick (direct /dev/input/js* — no pygame dependency,
        # avoids OpenCV Qt event loop conflicts)
        self.joystick = None
        try:
            self.joystick = LinuxJoystick(device)
            print(f"GamepadIntervention: {self.joystick.name}")
            print(f"  axes={self.joystick.num_axes}, buttons={self.joystick.num_buttons}")
        except OSError as e:
            print(f"GamepadIntervention: Cannot open {device}: {e}")
            print("  intervention disabled")

        self.left = False
        self.right = False
        self.deadzone = 0.15

        self.btn_stop_episode = False
        self.btn_succeed = False
        self.btn_fail = False

        # Speed & mode
        self.speed_idx = 1           # default 50%
        self.control_mode = "pose"   # "pose" or "joint"

    def _btn_edge(self, btn_id: int) -> bool:
        """Detect button press (buffered — survives quick press+release)."""
        if self.joystick is None:
            return False
        return self.joystick.consume_press(btn_id)

    def _dz(self, val: float) -> float:
        """Apply deadzone."""
        return val if abs(val) > self.deadzone else 0.0

    # ---- Pose mode (EE-frame, matches GamepadBase._update_pose_mode) ----

    def _pose_mode_action(self, left_x, left_y, right_x, right_y,
                          dpad_x, dpad_y, speed):
        """Compute 6D world-frame action from EE-frame gamepad input."""
        d_ee = np.array([left_y, -left_x, -right_y]) * speed
        r_ee = np.array([dpad_x, dpad_y, right_x]) * speed

        try:
            ee_quat = self.env.currpos[3:]
            R_ee = R.from_quat(ee_quat)
            d_world = R_ee.apply(d_ee)
            r_world = R_ee.apply(r_ee)
        except (AttributeError, IndexError):
            d_world = d_ee
            r_world = r_ee
        return np.concatenate([d_world, r_world])

    # ---- Joint mode (matches GamepadBase._update_joint_mode) ----

    def _joint_mode_action(self, left_x, left_y, right_x, right_y,
                           dpad_x, dpad_y, speed):
        """Compute 6D world-frame action from joint-space gamepad input.

        Maps sticks to joint deltas (same as GamepadBase._update_joint_mode),
        then uses FK to convert to the Cartesian action PiperEnv expects.
        """
        try:
            curr_joints = self.env.curr_joints.copy()
        except AttributeError:
            return np.zeros(6)

        step = self.JOINT_STEP * speed

        # GamepadBase mapping:
        #   J1: -left_x,  J2: -left_y,  J3: +right_y
        #   J4: +hat[0],  J5: -hat[1],  J6: +right_x
        # Linux dpad_y = -pygame hat[1], so -hat[1] = dpad_y
        joint_deltas = np.array([
            left_x * step,      # J1 base rotation
            -left_y * step,     # J2 shoulder
            right_y * step,     # J3 elbow
            dpad_x * step,      # J4 wrist yaw
            dpad_y * step,      # J5 wrist pitch
            right_x * step,     # J6 wrist roll
        ])

        target_joints = curr_joints + joint_deltas

        # Clip to joint limits (from TracIK solver)
        try:
            lo, hi = self.env.ik_solver.joint_limits
            target_joints = np.clip(target_joints, lo, hi)
        except (AttributeError, TypeError, ValueError):
            pass

        # FK → target Cartesian pose
        try:
            target_cart = self.env._solve_fk(target_joints)
        except Exception:
            return np.zeros(6)

        # Reverse-engineer action for PiperEnv.step():
        #   pos: nextpos[:3] = currpos[:3] + action[:3] * scale[0]
        #   rot: R_delta * R_current, R_delta = from_rotvec(action[3:6] * scale[1])
        scale = self.env.action_scale
        pos_action = (target_cart[:3] - self.env.currpos[:3]) / scale[0]

        R_target = R.from_quat(target_cart[3:])
        R_current = R.from_quat(self.env.currpos[3:])
        rot_action = (R_target * R_current.inv()).as_rotvec() / scale[1]

        return np.concatenate([pos_action, rot_action])

    # ---- Main gamepad read ----

    def _read_gamepad(self) -> np.ndarray:
        """Read gamepad and return 7D action (world frame for PiperEnv).

        Supports two control modes (toggled by Start):
          - pose:  EE-frame sticks (like GamepadBase._update_pose_mode)
          - joint: joint-space sticks (like GamepadBase._update_joint_mode)
        """
        if self.joystick is None:
            self.btn_succeed = False
            self.btn_fail = False
            self.btn_stop_episode = False
            return np.zeros(7 if self.gripper_enabled else 6)

        self.joystick.update()
        axes = self.joystick.axes

        # ---- Sticks (deadzone applied) ----
        left_x = self._dz(axes[self.AXIS_LEFT_X]) if self.AXIS_LEFT_X < len(axes) else 0.0
        left_y = self._dz(axes[self.AXIS_LEFT_Y]) if self.AXIS_LEFT_Y < len(axes) else 0.0
        right_x = self._dz(axes[self.AXIS_RIGHT_X]) if self.AXIS_RIGHT_X < len(axes) else 0.0
        right_y = self._dz(axes[self.AXIS_RIGHT_Y]) if self.AXIS_RIGHT_Y < len(axes) else 0.0
        dpad_x = axes[self.AXIS_DPAD_X] if self.AXIS_DPAD_X < len(axes) else 0.0
        dpad_y = axes[self.AXIS_DPAD_Y] if self.AXIS_DPAD_Y < len(axes) else 0.0

        # ---- Buttons ----
        # HIL-SERL labels
        self.btn_succeed = self._btn_edge(self.BUTTON_A)
        self.btn_fail = self._btn_edge(self.BUTTON_B)
        self.btn_stop_episode = self._btn_edge(self.BUTTON_X)

        # Speed control (LB = slower, RB = faster)
        if self._btn_edge(self.BUTTON_LB):
            self.speed_idx = max(0, self.speed_idx - 1)
            pct = self.SPEED_FACTORS[self.speed_idx]
            print(f"\n  ◀◀ 速度: {pct:.0%} [{'█' * int(pct * 4)}{'░' * (4 - int(pct * 4))}]")
        if self._btn_edge(self.BUTTON_RB):
            self.speed_idx = min(len(self.SPEED_FACTORS) - 1, self.speed_idx + 1)
            pct = self.SPEED_FACTORS[self.speed_idx]
            print(f"\n  ▶▶ 速度: {pct:.0%} [{'█' * int(pct * 4)}{'░' * (4 - int(pct * 4))}]")

        # Mode toggle (Start)
        if self._btn_edge(self.BUTTON_START):
            self.control_mode = "joint" if self.control_mode == "pose" else "pose"
            tag = "关节模式 (JOINT)" if self.control_mode == "joint" else "位姿模式 (POSE)"
            print(f"\n  {'=' * 40}")
            print(f"  >> 切换到: {tag}")
            print(f"  {'=' * 40}")

        # ---- Compute 6D action based on mode ----
        speed = self.SPEED_FACTORS[self.speed_idx]
        if self.control_mode == "pose":
            action6 = self._pose_mode_action(
                left_x, left_y, right_x, right_y, dpad_x, dpad_y, speed)
        else:
            action6 = self._joint_mode_action(
                left_x, left_y, right_x, right_y, dpad_x, dpad_y, speed)

        # ---- Gripper from triggers ----
        # Linux xpad: range [0, 1]; some drivers: [-1, 1].
        # max(0, x) handles both correctly.
        gripper = 0.0
        self.left = False
        self.right = False
        if self.AXIS_LT < len(axes):
            lt = max(0.0, axes[self.AXIS_LT])
            if lt > 0.3:
                gripper = -1.0
                self.left = True
        if self.AXIS_RT < len(axes):
            rt = max(0.0, axes[self.AXIS_RT])
            if rt > 0.3:
                gripper = 1.0
                self.right = True

        return np.concatenate([action6, [gripper]])

    def action(self, action: np.ndarray):
        expert_a = self._read_gamepad()
        intervened = False

        if np.linalg.norm(expert_a[:6]) > 0.001:
            intervened = True
        if self.gripper_enabled and (self.left or self.right):
            intervened = True

        if not self.gripper_enabled:
            expert_a = expert_a[:6]

        if intervened:
            return expert_a, True
        return action, False

    def step(self, action):
        new_action, replaced = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left"] = self.left
        info["right"] = self.right

        if self.btn_stop_episode:
            info["gamepad_stop_episode"] = True
        if self.btn_succeed:
            info["gamepad_succeed"] = True
        if self.btn_fail:
            info["gamepad_fail"] = True

        return obs, rew, done, truncated, info

    def close(self, **kwargs):
        if self.joystick is not None:
            self.joystick.close()
        super().close(**kwargs)


# ---- Robot-agnostic wrappers (ported from franka_env/envs/wrappers.py) ----


class HumanClassifierWrapper(gym.Wrapper):
    """Prompt human to label episode success after termination."""

    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if done:
            while True:
                try:
                    rew = int(input("Success? (1/0)"))
                    assert rew == 0 or rew == 1
                    break
                except Exception:
                    continue
        info["succeed"] = rew
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    """Compute reward from camera images using a learned classifier."""

    def __init__(self, env: Env, reward_classifier_func, target_hz=None):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.target_hz = target_hz

    def compute_reward(self, obs):
        if self.reward_classifier_func is not None:
            return self.reward_classifier_func(obs)
        return 0

    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = done or rew
        info["succeed"] = bool(rew)
        if self.target_hz is not None:
            time.sleep(max(0, 1 / self.target_hz - (time.time() - start_time)))
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["succeed"] = False
        return obs, info


class MultiStageBinaryRewardClassifierWrapper(gym.Wrapper):
    """Multi-stage task reward using sequential subtask classifiers."""

    def __init__(self, env: Env, reward_classifier_func: List[callable]):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.received = [False] * len(reward_classifier_func)

    def compute_reward(self, obs):
        rewards = [0] * len(self.reward_classifier_func)
        for i, classifier_func in enumerate(self.reward_classifier_func):
            if self.received[i]:
                continue
            logit = classifier_func(obs).item()
            if sigmoid(logit) >= 0.75:
                self.received[i] = True
                rewards[i] = 1
        return sum(rewards)

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = done or all(self.received)
        info["succeed"] = all(self.received)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.received = [False] * len(self.reward_classifier_func)
        info["succeed"] = False
        return obs, info


class Quat2EulerWrapper(gym.ObservationWrapper):
    """Convert tcp_pose from xyz+quat (7,) to xyz+euler (6,)."""

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        tcp_pose = observation["state"]["tcp_pose"]
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation


class Quat2R2Wrapper(gym.ObservationWrapper):
    """Convert tcp_pose from xyz+quat (7,) to xyz+rotation_matrix_2col (9,)."""

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(9,)
        )

    def observation(self, observation):
        tcp_pose = observation["state"]["tcp_pose"]
        r = R.from_quat(tcp_pose[3:]).as_matrix()
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], r[..., :2].flatten())
        )
        return observation


class GripperCloseEnv(gym.ActionWrapper):
    """Force gripper closed — reduces action from (7,) to (6,)."""

    def __init__(self, env):
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (7,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((7,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action):
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if "intervene_action" in info:
            info["intervene_action"] = info["intervene_action"][:6]
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class GripperPenaltyWrapper(gym.RewardWrapper):
    """Penalize unnecessary gripper state changes."""

    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"]["gripper_pose"][0]
        return obs, info

    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos > 0.5) or (
            action[6] > 0.5 and self.last_gripper_pos < -0.5
        ):
            return reward - self.penalty
        return reward

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        self.last_gripper_pos = observation["state"]["gripper_pose"][0]
        return observation, reward, terminated, truncated, info
