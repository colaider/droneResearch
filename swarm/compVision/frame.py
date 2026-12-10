from swarm.compVision.estimatorTypes import Frame, StereoFrame

import cv2
import numpy as np

class FrameProcessor:
    SUPPORTED_FILTERS = frozenset(("clahe", "gaussian", "median"))

    def __init__(self, image_filters: tuple[str, ...], filter_kernel_size: int, *, convert_to_grayscale: bool, filters_enabled: bool):
        self.image_filters = tuple(image_filters)
        self.convert_to_grayscale = convert_to_grayscale
        self.filters_enabled = filters_enabled
        self.filter_kernel_size = filter_kernel_size
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def preprocess(self, image, *, skip_filters=False):
        grayscale = isinstance(image, np.ndarray) and image.ndim == 2
        result = image.copy()
        if skip_filters or not self.filters_enabled:
            return result
        kernel = int(self.filter_kernel_size)
        for name in self.image_filters:
            if name == "clahe":
                if grayscale:
                    result = self.clahe.apply(result)

                else:
                    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
                    lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
                    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            elif name == "gaussian":
                result = cv2.GaussianBlur(result, (kernel, kernel), 0)

            elif name == "median":
                result = cv2.medianBlur(result, kernel)
        return result

    def process(self, frames, idx=None):
        left_timestamp = right_timestamp = None
        left_timestamp_ns = right_timestamp_ns = None
        skip_filters = False

        if isinstance(frames, StereoFrame):
            idx = frames.sequence_id
            skip_filters = frames.skip_preprocessing
            left_timestamp, right_timestamp = frames.left_timestamp, frames.right_timestamp
            left_timestamp_ns = frames.left_timestamp_ns
            right_timestamp_ns = frames.right_timestamp_ns
            frames = [frames.left, frames.right]

        grayscale = isinstance(frames[0], np.ndarray) and frames[0].ndim == 2
        if not grayscale:
            frames = [prepare_camera_frame(image) for image in frames]
        filtered = [self.preprocess(image, skip_filters=skip_filters) for image in frames]

        if grayscale:
            gray_frames = filtered
            prepared = [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) for image in filtered]

        else:
            prepared = filtered
            gray_frames = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in prepared]

        return Frame(frames=prepared, gray_frames=gray_frames,
                     idx=idx, left_timestamp=left_timestamp,
                     right_timestamp=right_timestamp,
                     left_timestamp_ns=left_timestamp_ns,
                     right_timestamp_ns=right_timestamp_ns)


def prepare_camera_frame(image, *, color_order="BGR", rotation=None, resolution=None):
    if color_order == "GRAY":
        result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    elif color_order in ("BGR", "RGB"):
        result = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if color_order == "RGB" else image.copy()

    if resolution is not None:
        resolution = tuple(int(v) for v in resolution)
        if (result.shape[1], result.shape[0]) != resolution:
            result = cv2.resize(result, resolution, interpolation=cv2.INTER_AREA)

    if rotation is not None:
        result = cv2.rotate(result, rotation)
    return result
