# PIPER Robot Infrastructure for HIL-SERL

## Goal

Replace `serl_robot_infra/franka_env` with a PIPER-specific implementation that provides the same Gymnasium interface, enabling HIL-SERL training on the PIPER arm.

## Design Decisions

- **Control mode:** End-effector pose delta (7D: dx,dy,dz,drx,dry,drz,gripper), matching Franka version
- **Architecture:** Direct connection (no Flask server). PiperEnv calls piper_sdk and Trac-IK in-process
- **IK backend:** Trac-IK via pytracik (already integrated in this repo)
- **Human intervention:** GamepadIntervention wrapper (replaces SpacemouseIntervention)

## File Structure

```
piper_env/
├── __init__.py
├── envs/
│   ├── __init__.py
│   ├── piper_env.py            # NEW: Core Gym environment
│   ├── wrappers.py             # NEW: GamepadIntervention + re-export shared wrappers
│   └── relative_env.py         # COPY from franka_env (robot-agnostic)
├── camera/                     # COPY from franka_env (robot-agnostic)
│   ├── __init__.py
│   ├── video_capture.py
│   ├── multi_video_capture.py
│   └── rs_capture.py
└── utils/                      # COPY from franka_env (robot-agnostic)
    ├── __init__.py
    ├── rotations.py
    └── transformations.py
```

## PiperEnv Design

### Configuration

```python
@dataclass
class PiperEnvConfig:
    can_name: str = "can0"
    urdf_path: str = "piper/piper.urdf"
    base_link: str = "base_link"
    tip_link: str = "link6"

    realsense_cameras: Dict = field(default_factory=dict)
    image_crop: Dict = field(default_factory=dict)
    image_size: int = 128

    reset_pose: np.ndarray       # xyz + euler (6,)
    target_pose: np.ndarray      # xyz + euler (6,)
    reward_threshold: np.ndarray # (6,)
    abs_pose_limit_high: np.ndarray  # (6,)
    abs_pose_limit_low: np.ndarray   # (6,)

    hz: int = 10
    action_scale: np.ndarray = np.array([0.02, 0.02, 0.02, 0.1, 0.1, 0.1, 1.0])
    max_episode_length: int = 100
    gripper_sleep: float = 0.5
    random_reset: bool = False
    random_xy_range: float = 0.01
    random_rz_range: float = 0.05
    joint_reset_period: int = 20
    display_image: bool = False
```

### Observation Space

```python
{
    "state": {
        "tcp_pose": Box(shape=(7,)),      # xyz + quat(xyzw)
        "tcp_vel": Box(shape=(6,)),       # estimated via finite difference
        "gripper_pose": Box(shape=(1,)),  # normalized [-1, 1]
    },
    "images": {
        "<name>": Box(shape=(128, 128, 3), dtype=uint8),
    }
}
```

No tcp_force/tcp_torque (PIPER has no F/T sensor).

### Action Space

```python
Box(low=-1, high=1, shape=(7,))
# [0:3] = xyz delta, [3:6] = rotation vector delta, [6] = gripper
```

### step() Flow

1. Scale action: `action * config.action_scale`
2. Compute target pose: `current_euler_pose + scaled_delta`
3. Clip to safety box: `clip_safety_box(target_pose)`
4. Convert euler target to quaternion
5. Trac-IK IK solve: `target_pose → joint_angles`
6. Send to robot: `piper_sdk.JointCtrl(*joint_angles_in_millideg)`
7. Send gripper command if changed
8. Sleep to maintain Hz
9. Read state, compute reward, return

### reset() Flow

1. Every N episodes: full joint reset (JointCtrl to zeros, wait)
2. IK solve reset_pose → joint angles
3. Interpolated move to reset pose (multi-step linear)
4. Optional random perturbation around reset_pose
5. Open gripper
6. Return initial observation

### State Reading

- Joint angles: `piper_sdk.GetArmJointMsgs()` → convert from millideg to radians
- TCP pose: Trac-IK FK from joint angles
- TCP velocity: Finite difference of TCP pose between steps
- Gripper: `piper_sdk.GetGripperMsgs()` → normalize to [-1, 1]

## GamepadIntervention Wrapper

```python
class GamepadIntervention(gym.ActionWrapper):
    """Gamepad-based human intervention for HIL-SERL."""
    # Reads gamepad via pygame (reuses gamepad_base.py input logic)
    # Maps joystick/dpad to 7D action matching env action space
    # When human input detected: overrides policy action
    # Sets info["intervene_action"] for the learning algorithm
```

## Shared Modules (copied from franka_env)

These are robot-agnostic and copied without modification:
- `camera/` — RealSense capture with threading
- `utils/rotations.py` — Quaternion/Euler conversions
- `utils/transformations.py` — Transform matrices
- `envs/relative_env.py` — End-effector frame wrapper

## Compatibility

The resulting PiperEnv is a drop-in replacement for FrankaEnv:
- Same observation space structure (minus force/torque)
- Same action space (7D pose delta)
- Same reward interface
- Compatible with all serl_launcher algorithms (SAC, BC, etc.)
- Compatible with existing wrappers (Quat2Euler, RewardClassifier, RelativeFrame)
