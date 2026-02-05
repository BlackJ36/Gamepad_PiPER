"""OpenCV-based camera capture — drop-in replacement for RSCapture."""
import cv2
import numpy as np


class CVCapture:
    """Camera capture using OpenCV VideoCapture.

    Same interface as RSCapture (name, read, close) so it works
    with the VideoCapture threading wrapper.

    Args:
        name: Camera display name.
        camera_id: Device index (0, 1, ...) or video file path.
        dim: (width, height) resolution.
        fps: Target frames per second.
    """

    def __init__(self, name, camera_id=0, dim=(640, 480), fps=30):
        self.name = name
        self.cap = cv2.VideoCapture(camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, dim[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, dim[1])
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera '{name}' (id={camera_id})"
            )

    def read(self):
        """Read a frame. Returns (success: bool, frame: ndarray)."""
        return self.cap.read()

    def close(self):
        """Release the camera."""
        self.cap.release()
