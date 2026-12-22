"""One interface for camera, video file, or image folder."""
import glob
import os

import cv2

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


class VideoSource:
    def __init__(self, source, size=(1280, 720)):
        self.size = size  # (width, height)
        self.cap = None
        self.images = None
        self.idx = 0

        if isinstance(source, str) and os.path.isdir(source):
            self.images = sorted(
                f for f in glob.glob(os.path.join(source, "*"))
                if f.lower().endswith(IMG_EXT)
            )
            if not self.images:
                raise ValueError(f"No images found in {source}")
        else:
            if isinstance(source, str) and source.isdigit():
                source = int(source)  # camera index
            self.cap = cv2.VideoCapture(source)
            if isinstance(source, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            if not self.cap.isOpened():
                raise IOError(f"Cannot open source: {source}")

    def read(self):
        """Returns (ok, frame). Same call for all three source types."""
        if self.images is not None:
            if self.idx >= len(self.images):
                return False, None
            frame = cv2.imread(self.images[self.idx])
            self.idx += 1
            if frame is not None and frame.shape[1] != self.size[0]:
                scale = self.size[0] / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
            return frame is not None, frame
        ok, frame = self.cap.read()
        if ok and frame.shape[1] > self.size[0] * 1.05:    # phone cameras send 1080p or more: slow
            scale = self.size[0] / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return ok, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()