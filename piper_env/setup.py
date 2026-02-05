from setuptools import setup, find_packages

setup(
    name="piper_env",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "gymnasium",
        "pyrealsense2",
        "opencv-python",
        "pyquaternion",
        "scipy",
        "numpy",
        "piper_sdk",
        "pygame<2.6.2",
    ],
)
