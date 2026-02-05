"""
PIPER 手柄演示录制脚本 (hil-serl 兼容格式)

用法:
    # 录制 20 个成功的演示 (带相机)
    python piper_env/record_demos.py --can can0 --camera 0 --successes 20

    # 多相机
    python piper_env/record_demos.py --can can0 --camera 0 2 --successes 10

操作说明:
    1. 用手柄操控机械臂完成任务
    2. A 按钮 → 标记成功，B 按钮 → 标记失败
    3. 只有成功的 episode 会被保存
    4. X 按钮 → 终止当前 episode
    5. 达到指定成功数后自动保存
    6. Ctrl+C → 强制退出并保存已有数据

输出:
    ./demo_data/piper_demos_{N}_{timestamp}.pkl

    Observation 格式与训练一致 (经过 SERLObsWrapper + ChunkingWrapper):
      {"state": (1, 13), "front": (1, 128, 128, 3), ...}

注意: 使用 pickle 序列化以兼容 hil-serl 的 ReplayBuffer (populate_data_store)。
      仅加载自己录制的文件，不要加载不信任的 pkl 文件。
"""
import os
import sys
import copy
import pickle as pkl  # noqa: S403 — required by hil-serl replay buffer format
import datetime
import argparse
import numpy as np
from tqdm import tqdm

# 确保项目根目录在 PYTHONPATH 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from piper_env.envs.piper_env import PiperEnv, DefaultPiperEnvConfig
from piper_env.envs.wrappers import (
    GamepadIntervention,
    HumanClassifierWrapper,
    Quat2EulerWrapper,
)
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper


# Proprioception keys — MUST match training config (piper_task/config.py)
PROPRIO_KEYS = ["tcp_pose", "tcp_vel", "gripper_pose"]


##############################################################################
# ===== 在这里配置你的任务参数 =====
##############################################################################

class DemoTaskConfig(DefaultPiperEnvConfig):
    """
    ★ 你需要修改这个类来适配你的任务 ★

    关键参数说明:
      RESET_POSE:          复位位姿 [x, y, z, roll, pitch, yaw] (meters, radians)
      TARGET_POSE:         目标位姿 (用于自动奖励判断)
      REWARD_THRESHOLD:    每个维度的成功阈值
      ABS_POSE_LIMIT_LOW:  工作空间下界 (安全限制)
      ABS_POSE_LIMIT_HIGH: 工作空间上界 (安全限制)
      ACTION_SCALE:        动作缩放 [xyz_scale, rotation_scale, gripper_scale]

    提示: 先用 test_piper_env.py --arm 读取当前关节角/位姿来确定合理的值
    """

    # euler 为标准 scipy xyz 约定 [roll, pitch, yaw] (radians)
    # 零位 FK: xyz≈[0.056, 0, 0.213], euler≈[0, 1.484, 0]
    RESET_POSE = np.array([0.0561, 0.0, 0.2132, 0.0, 1.484, 0.0])
    TARGET_POSE = np.array([0.20, 0.0, 0.25, 0.0, 1.484, 0.0])
    REWARD_THRESHOLD = np.array([0.02, 0.02, 0.02, 0.2, 0.2, 0.2])
    ABS_POSE_LIMIT_LOW = np.array([0.0, -0.3, 0.05, -1.0, 0.5, -1.0])
    ABS_POSE_LIMIT_HIGH = np.array([0.40, 0.3, 0.50, 1.0, 2.5, 1.0])
    ACTION_SCALE = np.array([0.02, 0.1, 1.0])
    MOVEMENT_SPEED = 50
    GRIPPER_SLEEP = 0.5
    MAX_EPISODE_LENGTH = 500
    JOINT_RESET_PERIOD = 10


##############################################################################


def make_env(args):
    """创建带完整 wrapper 链的环境 (与训练 config 一致)

    Wrapper 顺序:
        PiperEnv → GamepadIntervention → [HumanClassifierWrapper]
                 → Quat2EulerWrapper → SERLObsWrapper → ChunkingWrapper
    """
    config = DemoTaskConfig()
    config.CAN_NAME = args.can
    config.DISPLAY_IMAGE = True

    # 配置相机
    if args.camera is not None:
        cameras = {}
        for i, cam_id in enumerate(args.camera):
            name = ["front", "wrist", "side"][i] if i < 3 else f"cam_{i}"
            cameras[name] = {"camera_id": cam_id, "dim": (640, 480), "fps": 30}
        config.REALSENSE_CAMERAS = cameras

    # 创建环境
    env = PiperEnv(
        hz=args.hz,
        fake_env=args.fake,
        save_video=args.save_video,
        config=config,
    )

    # Intervention wrapper (在 obs wrapper 之前, 与训练一致)
    env = GamepadIntervention(env)

    # 可选: 键盘标注 (不推荐, 用 --gamepad-label 代替)
    if not args.auto_reward and not args.gamepad_label:
        env = HumanClassifierWrapper(env)

    # Observation wrappers (与训练 config 完全一致)
    env = Quat2EulerWrapper(env)
    env = SERLObsWrapper(env, proprio_keys=PROPRIO_KEYS)
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

    return env


def record(args):
    if args.camera is None:
        print("WARNING: 未指定相机 (--camera)。录制的 demo 不含图像，")
        print("         不能用于 pixel-based SAC 训练。")
        print("         建议: python piper_env/record_demos.py --camera 0 ...")
        print()

    env = make_env(args)
    obs, info = env.reset()
    print("\nReset 完成，开始录制")
    print(f"目标: 收集 {args.successes} 个成功演示")
    print("─" * 50)
    print("手柄操作:")
    print("  左摇杆      → XY 平移 (位姿) / J1+J2 (关节)")
    print("  右摇杆      → Z平移+Z旋转 (位姿) / J3+J6 (关节)")
    print("  十字键      → XY 旋转 (位姿) / J4+J5 (关节)")
    print("  LT / RT     → 夹爪关闭 / 打开")
    print("  LB / RB     → 减速 / 加速 (25%~100%)")
    print("  Start       → 切换 位姿/关节 模式")
    print("  X 按钮      → 开始录制 / 终止当前 episode")
    print("  A 按钮      → 标记本次成功 ✓")
    print("  B 按钮      → 标记本次失败 ✗")
    print("  Ctrl+C      → 强制退出并保存")
    print("─" * 50 + "\n")

    def wait_for_x(env, obs):
        """等待按 X 开始录制，期间可以自由操控手柄调整位姿（不记录）。"""
        print("  [等待 X 开始录制] 可操控手柄调整位姿...")
        dbg_count = 0
        while True:
            action = np.zeros(env.action_space.shape)
            obs, _, _, _, info = env.step(action)
            # 调试: 每 10 步打印实际执行的动作
            if dbg_count % 10 == 0:
                act = info.get("intervene_action", action)
                act_str = np.array2string(np.asarray(act).flatten()[:7], precision=3, suppress_small=True)
                print(f"  [wait] step={dbg_count} action={act_str}")
            dbg_count += 1
            if info.get("gamepad_stop_episode", False):
                print("  [X] 开始录制!")
                return obs

    transitions = []
    success_count = 0
    episode_count = 0
    pbar = tqdm(total=args.successes, desc="成功演示数")
    trajectory = []
    returns = 0

    # 第一个 episode: 等待 X 开始
    obs = wait_for_x(env, obs)

    try:
        while success_count < args.successes:
            # 发送零动作，等待手柄干预覆盖
            actions = np.zeros(env.action_space.shape)
            next_obs, rew, done, truncated, info = env.step(actions)
            returns += rew

            # 记录实际执行的动作（人类干预 > 策略动作）
            if "intervene_action" in info:
                actions = info["intervene_action"]

            # 手柄按钮: X → 终止当前 episode（录制中按 X = 终止）
            if info.get("gamepad_stop_episode", False):
                print(f"\n[X] 终止 Episode {episode_count}")
                done = True

            # 手柄按钮: A → 标记成功, B → 标记失败
            if info.get("gamepad_succeed", False):
                rew = 1
                done = True
                info["succeed"] = True
            elif info.get("gamepad_fail", False):
                rew = 0
                done = True
                info["succeed"] = False

            # 自动奖励模式
            if args.auto_reward and not done:
                if rew:
                    done = True
                    info["succeed"] = True

            transition = copy.deepcopy(
                dict(
                    observations=obs,
                    actions=actions,
                    next_observations=next_obs,
                    rewards=rew,
                    masks=1.0 - done,
                    dones=done,
                )
            )
            trajectory.append(transition)
            pbar.set_description(f"Episode {episode_count} | Step {len(trajectory)} | Return: {returns:.1f}")

            obs = next_obs
            if done:
                episode_count += 1
                if info.get("succeed", False):
                    for t in trajectory:
                        transitions.append(copy.deepcopy(t))
                    success_count += 1
                    pbar.update(1)
                    print(f"  Episode {episode_count}: ✓ OK ({len(trajectory)} steps)")
                else:
                    print(f"  Episode {episode_count}: ✗ FAIL, discarded")

                trajectory = []
                returns = 0
                obs, info = env.reset()
                obs = wait_for_x(env, obs)

    except KeyboardInterrupt:
        print(f"\nCtrl+C. Collected {success_count}/{args.successes} successful demos")

    finally:
        # 保存 (pickle 格式兼容 hil-serl 的 populate_data_store)
        if transitions:
            os.makedirs("./demo_data", exist_ok=True)
            uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            file_name = f"./demo_data/piper_demos_{len(transitions)}trans_{success_count}eps_{uuid}.pkl"
            with open(file_name, "wb") as f:
                pkl.dump(transitions, f)
            print(f"\nSaved {success_count} demos ({len(transitions)} transitions) -> {file_name}")
        else:
            print("\nNo successful demos, nothing saved")

        # 安全回位并释放资源（env.close 内部会先移回 reset pose）
        env.close()
        print("Shutdown complete.")


def main():
    parser = argparse.ArgumentParser(description="PIPER 手柄演示录制 (hil-serl 兼容)")
    parser.add_argument("--can", type=str, default="can0", help="CAN 接口名")
    parser.add_argument("--camera", type=int, nargs="*", default=None,
                        help="OpenCV 相机 ID，可多个 (例: --camera 0 2)")
    parser.add_argument("--successes", type=int, default=20, help="需要录制的成功演示数")
    parser.add_argument("--hz", type=int, default=10, help="控制频率")
    parser.add_argument("--fake", action="store_true", help="用 fake_env 测试流程（不连硬件）")
    parser.add_argument("--auto-reward", action="store_true",
                        help="用位姿距离自动判断成功")
    parser.add_argument("--gamepad-label", action="store_true",
                        help="用手柄 A/B 按钮标注成功/失败（否则用键盘 input）")
    parser.add_argument("--save-video", action="store_true", help="录制视频")
    args = parser.parse_args()
    record(args)


if __name__ == "__main__":
    main()
