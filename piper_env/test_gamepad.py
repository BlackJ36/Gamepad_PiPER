"""快速诊断手柄输入 — 检查 pygame 能否读到手柄轴/按键数据"""
import pygame
import time

pygame.init()
pygame.joystick.init()

print(f"检测到 {pygame.joystick.get_count()} 个手柄")
if pygame.joystick.get_count() == 0:
    print("未检测到手柄，请检查连接")
    exit(1)

js = pygame.joystick.Joystick(0)
js.init()
print(f"手柄: {js.get_name()}")
print(f"  轴数: {js.get_numaxes()}")
print(f"  按钮数: {js.get_numbuttons()}")
print(f"  hat数: {js.get_numhats()}")
print("\n开始读取手柄数据（Ctrl+C 退出）...\n")

# 有些 Linux 环境需要创建一个小窗口才能收到事件
try:
    pygame.display.set_mode((1, 1))
    print("(已创建 pygame 显示窗口以接收事件)")
except Exception:
    print("(无法创建显示窗口，尝试无窗口模式)")

try:
    while True:
        pygame.event.pump()

        axes = [f"{js.get_axis(i):+.2f}" for i in range(js.get_numaxes())]
        buttons = [str(js.get_button(i)) for i in range(js.get_numbuttons())]
        hats = [str(js.get_hat(i)) for i in range(js.get_numhats())]

        print(f"\r  轴: [{', '.join(axes)}]  按钮: [{', '.join(buttons)}]  HAT: [{', '.join(hats)}]", end="", flush=True)
        time.sleep(0.1)
except KeyboardInterrupt:
    print("\n\n退出")
    pygame.quit()
