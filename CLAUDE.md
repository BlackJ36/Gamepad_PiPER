# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Gamepad teleoperation for the PIPER 6-DOF robotic arm. Uses a standard gamepad to control the arm in joint-space or Cartesian task-space, with real-time 3D web visualization via Viser.

## Running the Project

```bash
# Virtual mode (no hardware required) — start here for development
python3 main_virtual.py

# Physical robot (requires CAN interface + piper_sdk)
sudo ip link set can0 up type can bitrate 1000000
python3 main.py

# Web visualization opens at http://localhost:8080
```

## Installation

Requires Python >= 3.10 (3.9 for pinocchio). Recommended: conda environment + pytracik backend.

```bash
# Common dependencies
pip3 install -r requirements_common.txt --upgrade

# pytracik (recommended IK backend)
cd pytracik
pip install -r requirements.txt
sudo apt install g++ libboost-all-dev libeigen3-dev liborocos-kdl-dev libnlopt-dev libnlopt-cxx-dev
python setup_linux.py install --user
```

## Architecture

### Inheritance Chain

```
GamepadBase (src/gamepad_base.py)
  └─ RoboticArmController (src/gamepad_*.py — one per IK backend)
       └─ Teleop (main.py or main_virtual.py — adds hardware control)
```

- **GamepadBase** — All input handling, visualization, state management, button mapping, gripper logic, position memory, speed control. Contains the `update()` loop and `get_state()` API. Runs Viser visualization in a separate process via `multiprocessing.Queue`.
- **RoboticArmController** — Thin adapter (30-90 lines) that wires a `Kinematic` solver into `GamepadBase` by implementing `_joint_to_pose()` (FK) and `_pose_to_joint()` (IK).
- **Teleop** — In `main.py`, adds physical arm control via `piper_sdk` (`C_PiperInterface_V2`). In `main_virtual.py`, this is a pass-through.

### IK Backend Selection

Done by changing the import in `main.py` / `main_virtual.py`:

| Import | Backend | File |
|--------|---------|------|
| `src.gamepad_trac_ik` | Trac-IK (recommended) | `kinematic_trac_ik.py` |
| `src.gamepad_pin` | Pinocchio + CasADi | `kinematic_pin.py` |
| `src.gamepad_limit` | PyRoKi (with joint limits) | `kinematic_limit.py` |
| `src.gamepad_no_limit` | PyRoKi (no limits) | `kinematic_no_limit.py` |
| `src.gamepad_curobo` | NVIDIA cuRobo (GPU) | `kinematic_curobo.py` |

Each `kinematic_*.py` implements a `Kinematic` class with `solve_fk()` and `solve_ik()`.

### Key Conventions

- Joint angles are always in **radians** internally
- Poses use `[x, y, z, qw, qx, qy, qz]` format (wxyz quaternion)
- RPY display uses degrees; translations in meters
- PIPER has 6 arm joints + 1 gripper (7 total)
- Button mappings differ between Windows and Linux (auto-detected via `pygame.display.get_driver()`)
- Control loop runs at ~200 Hz (5ms `pygame.time.wait`)

### Robot Model

- URDF: `piper/piper.urdf` (SolidWorks-generated, 6-DOF + gripper)
- Meshes: `piper/meshes/*.STL`
- Kinematic chain: `base_link` → `link6` (end-effector)
- Gripper max width: 0.07m

### Submodules

- `pytracik/` — ROS-free Trac-IK C++ library with Python bindings (pybind11)
- `hil-serl/` — Human-in-the-Loop RL framework (SAC-based, originally for Franka)

## Hardware Communication

`piper_sdk.C_PiperInterface_V2` communicates over CAN bus. Two command modes:
- **0x00** — Position/velocity control (safe, default)
- **0xAD** — Fast response mode (dangerous, bypasses safety checks)

Angle conversion for the SDK: `degrees * 1000` (integer). Position: `meters * 1e6` (integer).
