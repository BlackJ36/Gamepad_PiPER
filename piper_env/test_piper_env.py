"""
piper_env 分级验证脚本

用法:
    # Level 1: 纯导入测试（无硬件）
    python piper_env/test_piper_env.py

    # Level 2: 相机测试（需要 USB 摄像头）
    python piper_env/test_piper_env.py --camera 0

    # Level 3: 机械臂测试（需要 CAN 接口 + PIPER 臂）
    python piper_env/test_piper_env.py --arm --can can0

    # Level 4: 完整测试（机械臂 + 相机 + 手柄）
    python piper_env/test_piper_env.py --arm --can can0 --camera 0 --gamepad
"""
import os
import sys
import argparse
import numpy as np
import time

# 确保项目根目录在 PYTHONPATH 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_level1_imports():
    """Level 1: 纯导入 + fake_env 测试（无需任何硬件）"""
    print("=" * 60)
    print("Level 1: 导入与 fake_env 测试")
    print("=" * 60)
    errors = []

    # 1.1 Utils
    try:
        from piper_env.utils.rotations import quat_2_euler, euler_2_quat
        euler_in = np.array([3.14, 0.0, 0.0])
        q = euler_2_quat(euler_in)
        euler_out = quat_2_euler(q)
        assert np.allclose(euler_in, euler_out, atol=0.01), f"Roundtrip failed: {euler_in} != {euler_out}"
        print("  [PASS] utils/rotations.py — euler<->quat roundtrip")
    except Exception as e:
        errors.append(f"rotations: {e}")
        print(f"  [FAIL] utils/rotations.py — {e}")

    try:
        from piper_env.utils.transformations import (
            construct_transform_matrix,
            construct_homogeneous_matrix,
            construct_adjoint_matrix,
        )
        pose = np.array([0.1, 0.2, 0.3, 0, 0, 0, 1])  # identity rotation
        T = construct_transform_matrix(pose)
        assert T.shape == (6, 6), f"Wrong shape: {T.shape}"
        H = construct_homogeneous_matrix(pose)
        assert H.shape == (4, 4), f"Wrong shape: {H.shape}"
        assert np.isclose(H[3, 3], 1.0), "H[3,3] should be 1"
        print("  [PASS] utils/transformations.py — matrix construction")
    except Exception as e:
        errors.append(f"transformations: {e}")
        print(f"  [FAIL] utils/transformations.py — {e}")

    # 1.2 PiperEnv fake
    try:
        from piper_env.envs.piper_env import PiperEnv, DefaultPiperEnvConfig
        cfg = DefaultPiperEnvConfig()
        cfg.ABS_POSE_LIMIT_LOW = np.array([-0.5, -0.5, 0.0, 2.0, -1.0, -1.0])
        cfg.ABS_POSE_LIMIT_HIGH = np.array([0.5, 0.5, 0.5, 3.5, 1.0, 1.0])
        cfg.RESET_POSE = np.array([0.2, 0.0, 0.15, 3.14, 0.0, 0.0])
        cfg.TARGET_POSE = np.array([0.25, 0.0, 0.10, 3.14, 0.0, 0.0])
        cfg.REWARD_THRESHOLD = np.array([0.02, 0.02, 0.02, 0.1, 0.1, 0.1])

        env = PiperEnv(hz=10, fake_env=True, config=cfg)
        assert env.action_space.shape == (7,), f"Action space wrong: {env.action_space.shape}"
        assert "tcp_pose" in env.observation_space["state"].spaces
        assert "tcp_vel" in env.observation_space["state"].spaces
        assert "gripper_pose" in env.observation_space["state"].spaces
        print("  [PASS] PiperEnv(fake_env=True) — 创建 + spaces 正确")
    except Exception as e:
        errors.append(f"PiperEnv fake: {e}")
        print(f"  [FAIL] PiperEnv(fake_env=True) — {e}")

    # 1.3 Wrappers
    try:
        from piper_env.envs.wrappers import (
            Quat2EulerWrapper,
            Quat2R2Wrapper,
            GripperCloseEnv,
            GripperPenaltyWrapper,
            HumanClassifierWrapper,
            MultiCameraBinaryRewardClassifierWrapper,
            GamepadIntervention,
        )

        env2 = Quat2EulerWrapper(PiperEnv(hz=10, fake_env=True, config=cfg))
        assert env2.observation_space["state"]["tcp_pose"].shape == (6,)
        print("  [PASS] Quat2EulerWrapper — tcp_pose (7,) → (6,)")

        env3 = Quat2R2Wrapper(PiperEnv(hz=10, fake_env=True, config=cfg))
        assert env3.observation_space["state"]["tcp_pose"].shape == (9,)
        print("  [PASS] Quat2R2Wrapper — tcp_pose (7,) → (9,)")

        env4 = GripperCloseEnv(PiperEnv(hz=10, fake_env=True, config=cfg))
        assert env4.action_space.shape == (6,)
        print("  [PASS] GripperCloseEnv — action (7,) → (6,)")

    except Exception as e:
        errors.append(f"wrappers: {e}")
        print(f"  [FAIL] wrappers — {e}")

    # 1.4 RelativeFrame
    try:
        from piper_env.envs.relative_env import RelativeFrame, DualRelativeFrame
        print("  [PASS] relative_env.py — import OK")
    except Exception as e:
        errors.append(f"relative_env: {e}")
        print(f"  [FAIL] relative_env.py — {e}")

    return errors


def test_level2_camera(camera_id):
    """Level 2: OpenCV 相机测试"""
    print()
    print("=" * 60)
    print(f"Level 2: OpenCV 相机测试 (camera_id={camera_id})")
    print("=" * 60)
    errors = []

    # 2.1 CVCapture 直接读取
    try:
        from piper_env.camera.cv_capture import CVCapture
        cap = CVCapture(name="test_cam", camera_id=camera_id)
        ret, frame = cap.read()
        assert ret, "Camera read failed"
        assert frame is not None and frame.ndim == 3, f"Bad frame shape: {frame.shape if frame is not None else None}"
        print(f"  [PASS] CVCapture — 读取帧 {frame.shape} (H×W×C)")
        cap.close()
    except Exception as e:
        errors.append(f"CVCapture: {e}")
        print(f"  [FAIL] CVCapture — {e}")
        return errors

    # 2.2 VideoCapture 线程包装
    try:
        from piper_env.camera.cv_capture import CVCapture
        from piper_env.camera.video_capture import VideoCapture
        raw = CVCapture(name="test_cam", camera_id=camera_id)
        threaded = VideoCapture(raw)
        frame = threaded.read()
        assert frame is not None and frame.ndim == 3
        print(f"  [PASS] VideoCapture(CVCapture) — 线程读取 {frame.shape}")
        threaded.close()
    except Exception as e:
        errors.append(f"VideoCapture: {e}")
        print(f"  [FAIL] VideoCapture(CVCapture) — {e}")
        return errors

    # 2.3 PiperEnv 配置 OpenCV 相机
    try:
        import cv2
        from piper_env.envs.piper_env import PiperEnv, DefaultPiperEnvConfig

        cfg = DefaultPiperEnvConfig()
        cfg.ABS_POSE_LIMIT_LOW = np.array([-0.5, -0.5, 0.0, 2.0, -1.0, -1.0])
        cfg.ABS_POSE_LIMIT_HIGH = np.array([0.5, 0.5, 0.5, 3.5, 1.0, 1.0])
        cfg.RESET_POSE = np.array([0.2, 0.0, 0.15, 3.14, 0.0, 0.0])
        cfg.TARGET_POSE = np.array([0.25, 0.0, 0.10, 3.14, 0.0, 0.0])
        cfg.REWARD_THRESHOLD = np.array([0.02, 0.02, 0.02, 0.1, 0.1, 0.1])
        cfg.REALSENSE_CAMERAS = {
            "front": {"camera_id": camera_id, "dim": (640, 480), "fps": 30},
        }

        env = PiperEnv(hz=10, fake_env=True, config=cfg)
        # fake_env=True 不会初始化相机，手动调 init_cameras
        env.init_cameras(cfg.REALSENSE_CAMERAS)
        images = env.get_im()
        assert "front" in images, f"Missing 'front' key, got {list(images.keys())}"
        img = images["front"]
        assert img.shape == (128, 128, 3), f"Image wrong shape: {img.shape}"
        print(f"  [PASS] PiperEnv.get_im() — 通过 env 获取相机图像 {img.shape}")
        env.close_cameras()
    except Exception as e:
        errors.append(f"PiperEnv camera: {e}")
        print(f"  [FAIL] PiperEnv.get_im() — {e}")

    return errors


def test_level3_arm(can_name):
    """Level 3: PIPER 机械臂测试"""
    print()
    print("=" * 60)
    print(f"Level 3: PIPER 机械臂测试 (CAN={can_name})")
    print("=" * 60)
    errors = []

    # 3.1 Trac-IK FK/IK
    try:
        from trac_ik import TracIK
        from piper_env.envs.piper_env import DefaultPiperEnvConfig
        cfg = DefaultPiperEnvConfig()
        solver = TracIK(
            base_link_name=cfg.BASE_LINK,
            tip_link_name=cfg.TIP_LINK,
            urdf_path=cfg.URDF_PATH,
            timeout=0.005,
            epsilon=0.00001,
            solver_type="Speed",
        )
        joints_zero = np.zeros(6)
        pos, rotmat = solver.fk(joints_zero)
        assert pos.shape == (3,), f"FK position wrong shape: {pos.shape}"
        print(f"  [PASS] Trac-IK FK — 零位位姿: xyz={np.round(pos, 4)}")

        from scipy.spatial.transform import Rotation
        quat_xyzw = Rotation.from_matrix(rotmat).as_quat()
        ik_result = solver.ik(pos, rotmat, seed_jnt_values=joints_zero)
        assert ik_result is not None, "IK failed for zero pose"
        print(f"  [PASS] Trac-IK IK — 逆解成功: joints={np.round(ik_result, 4)}")
    except Exception as e:
        errors.append(f"Trac-IK: {e}")
        print(f"  [FAIL] Trac-IK — {e}")
        return errors

    # 3.2 PIPER SDK 连接 + 读状态
    try:
        from piper_env.envs.piper_env import PiperEnv, DefaultPiperEnvConfig

        cfg = DefaultPiperEnvConfig()
        cfg.CAN_NAME = can_name
        cfg.ABS_POSE_LIMIT_LOW = np.array([-0.5, -0.5, 0.0, 2.0, -1.0, -1.0])
        cfg.ABS_POSE_LIMIT_HIGH = np.array([0.5, 0.5, 0.5, 3.5, 1.0, 1.0])
        cfg.RESET_POSE = np.array([0.2, 0.0, 0.15, 3.14, 0.0, 0.0])
        cfg.TARGET_POSE = np.array([0.25, 0.0, 0.10, 3.14, 0.0, 0.0])
        cfg.REWARD_THRESHOLD = np.array([0.02, 0.02, 0.02, 0.1, 0.1, 0.1])
        cfg.MOVEMENT_SPEED = 30  # 慢速测试

        print("  [....] 正在连接 PIPER 臂...")
        env = PiperEnv(hz=10, fake_env=False, config=cfg)
        print(f"  [PASS] PiperEnv 创建成功")

        # 读状态
        env._update_currpos()
        print(f"  [PASS] 当前关节角 (rad): {np.round(env.curr_joints, 4)}")
        print(f"  [PASS] 当前 TCP 位姿: xyz={np.round(env.currpos[:3], 4)}")
        print(f"  [PASS] 当前夹爪: {env.curr_gripper_pos[0]:.3f} ([-1,1])")

    except Exception as e:
        errors.append(f"PiperEnv arm: {e}")
        print(f"  [FAIL] PiperEnv 创建 — {e}")
        return errors

    # 3.3 Reset 测试
    try:
        print("  [....] 执行 reset (机械臂将移动到复位位置)...")
        obs, info = env.reset(joint_reset=True)
        print(f"  [PASS] reset 完成 — tcp_pose: {np.round(obs['state']['tcp_pose'][:3], 4)}")
    except Exception as e:
        errors.append(f"reset: {e}")
        print(f"  [FAIL] reset — {e}")

    # 3.4 Step 测试（微小动作）
    try:
        print("  [....] 执行 5 步微小动作...")
        for i in range(5):
            action = np.zeros(7)
            action[2] = 0.1  # 微小 Z 方向增量
            obs, reward, done, truncated, info = env.step(action)
        print(f"  [PASS] step x5 — tcp_pose: {np.round(obs['state']['tcp_pose'][:3], 4)}, reward={reward}")
    except Exception as e:
        errors.append(f"step: {e}")
        print(f"  [FAIL] step — {e}")

    try:
        env.close()
        print(f"  [PASS] env.close()")
    except Exception as e:
        print(f"  [WARN] close — {e}")

    return errors


def test_level4_gamepad():
    """Level 4: 手柄干预测试"""
    print()
    print("=" * 60)
    print("Level 4: 手柄干预测试")
    print("=" * 60)
    errors = []

    try:
        import pygame
        pygame.init()
        pygame.joystick.init()
        count = pygame.joystick.get_count()
        if count == 0:
            print("  [SKIP] 未检测到手柄")
            return errors

        js = pygame.joystick.Joystick(0)
        js.init()
        print(f"  [PASS] 检测到手柄: {js.get_name()}")
        print(f"         轴数: {js.get_numaxes()}, 按钮数: {js.get_numbuttons()}, 方向键: {js.get_numhats()}")

        from piper_env.envs.wrappers import GamepadIntervention
        from piper_env.envs.piper_env import PiperEnv, DefaultPiperEnvConfig

        cfg = DefaultPiperEnvConfig()
        cfg.ABS_POSE_LIMIT_LOW = np.array([-0.5, -0.5, 0.0, 2.0, -1.0, -1.0])
        cfg.ABS_POSE_LIMIT_HIGH = np.array([0.5, 0.5, 0.5, 3.5, 1.0, 1.0])
        base_env = PiperEnv(hz=10, fake_env=True, config=cfg)
        env = GamepadIntervention(base_env)

        print("  [....] 读取手柄 3 秒，请随意操作手柄...")
        for _ in range(30):
            action = np.zeros(7)
            new_action, replaced = env.action(action)
            if replaced:
                print(f"         干预动作: {np.round(new_action, 3)}")
            time.sleep(0.1)

        print("  [PASS] GamepadIntervention 读取正常")
        pygame.quit()

    except Exception as e:
        errors.append(f"gamepad: {e}")
        print(f"  [FAIL] 手柄测试 — {e}")

    return errors


def main():
    parser = argparse.ArgumentParser(description="piper_env 分级验证")
    parser.add_argument("--camera", type=int, default=None, help="OpenCV 相机 ID (例: 0)")
    parser.add_argument("--arm", action="store_true", help="测试 PIPER 机械臂")
    parser.add_argument("--can", type=str, default="can0", help="CAN 接口名 (默认: can0)")
    parser.add_argument("--gamepad", action="store_true", help="测试手柄干预")
    args = parser.parse_args()

    all_errors = []

    # Level 1: 始终运行
    all_errors.extend(test_level1_imports())

    # Level 2: 相机测试
    if args.camera is not None:
        all_errors.extend(test_level2_camera(args.camera))

    # Level 3: 机械臂测试
    if args.arm:
        all_errors.extend(test_level3_arm(args.can))

    # Level 4: 手柄测试
    if args.gamepad:
        all_errors.extend(test_level4_gamepad())

    # 总结
    print()
    print("=" * 60)
    if all_errors:
        print(f"结果: {len(all_errors)} 个错误")
        for e in all_errors:
            print(f"  - {e}")
    else:
        print("结果: 全部通过!")
    print("=" * 60)

    return len(all_errors)


if __name__ == "__main__":
    sys.exit(main())
