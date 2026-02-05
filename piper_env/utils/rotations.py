from scipy.spatial.transform import Rotation as R
import numpy as np


def quat_2_euler(quat_xyzw):
    """Quaternion [x,y,z,w] → euler [roll, pitch, yaw] (xyz convention, radians)."""
    return R.from_quat(quat_xyzw).as_euler("xyz")


def euler_2_quat(euler_xyz):
    """Euler [roll, pitch, yaw] (xyz convention, radians) → quaternion [x,y,z,w]."""
    return R.from_euler("xyz", euler_xyz).as_quat()
