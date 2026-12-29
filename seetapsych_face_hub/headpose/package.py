# -*- coding: utf-8 -*-

"""6DRepNet head pose estimation for faces found by an upstream detector.

The ONNX graph regresses a continuous 6D rotation representation that maps to a
3x3 rotation matrix; this package decomposes that matrix into ``(pitch, yaw,
roll)`` Euler angles in degrees. Pre- and post-processing follow the reference
ONNX export ``yakhyo/head-pose-estimation`` (MIT); see the ``README.md`` next to
this file for attribution.
"""

from typing import Any

import cv2
import numpy
from seetapsych_lib import api
from seetapsych_lib.onnx.session import OnnxSession

__all__ = [
    "Instance",
    "Package",
    "load",
]

# ImageNet statistics used by the reference 6DRepNet preprocessing.
_INPUT_MEAN = numpy.array([0.485, 0.456, 0.406], dtype=numpy.float32)
_INPUT_STD = numpy.array([0.229, 0.224, 0.225], dtype=numpy.float32)


def _expand_bbox(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    factor: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Grow a face box into a full-head box and clamp it to the frame.

    The horizontal margin scales with the box height and the vertical margin
    with the box width, matching the reference 6DRepNet crop.

    Args:
        x_min: Left edge of the detector box in pixels.
        y_min: Top edge of the detector box in pixels.
        x_max: Right edge of the detector box in pixels.
        y_max: Bottom edge of the detector box in pixels.
        factor: Expansion ratio applied to the perpendicular box dimension.
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        Clamped ``(left, top, right, bottom)`` integer pixel coordinates.
    """
    box_w = x_max - x_min
    box_h = y_max - y_min

    margin_x = int(factor * box_h)
    margin_y = int(factor * box_w)

    left = max(0, int(x_min) - margin_x)
    top = max(0, int(y_min) - margin_y)
    right = min(width, int(x_max) + margin_x)
    bottom = min(height, int(y_max) + margin_y)
    return left, top, right, bottom


class Instance(api.Instance):
    def __init__(self, model_path: str, device: api.Device, bbox_expand: float = 0.2):
        self.__session = OnnxSession(model_path, device)
        self.__bbox_expand = bbox_expand
        input_shape = self.__session.session.get_inputs()[0].shape
        self.__input_size = (int(input_shape[3]), int(input_shape[2]))  # (width, height)

    def __preprocess(self, face_image: numpy.ndarray) -> numpy.ndarray:
        image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.__input_size)
        image = image.astype(numpy.float32) / 255.0
        image = (image - _INPUT_MEAN) / _INPUT_STD
        image = numpy.transpose(image, (2, 0, 1))  # HWC -> CHW
        return numpy.expand_dims(image, axis=0).astype(numpy.float32)

    @staticmethod
    def rotation_matrix_to_euler(rotation_matrix: numpy.ndarray) -> tuple[float, float, float]:
        """Decompose a 3x3 rotation matrix into ``(pitch, yaw, roll)`` degrees.

        Args:
            rotation_matrix: A ``(3, 3)`` rotation matrix.

        Returns:
            Pitch, yaw and roll in degrees, equivalent to
            ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``.
        """
        r = rotation_matrix
        sy = float(numpy.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2))
        if sy < 1e-6:
            pitch = numpy.arctan2(-r[1, 2], r[1, 1])
            yaw = numpy.arctan2(-r[2, 0], sy)
            roll = 0.0
        else:
            pitch = numpy.arctan2(r[2, 1], r[2, 2])
            yaw = numpy.arctan2(-r[2, 0], sy)
            roll = numpy.arctan2(r[1, 0], r[0, 0])
        return float(numpy.degrees(pitch)), float(numpy.degrees(yaw)), float(numpy.degrees(roll))

    def __estimate(self, face_image: numpy.ndarray) -> tuple[float, float, float]:
        input_tensor = self.__preprocess(face_image)
        outputs = self.__session.forward([input_tensor])
        return self.rotation_matrix_to_euler(numpy.asarray(outputs[0])[0])

    def inference(self, *, data: dict[str, Any], report: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        input_data = data["default"]
        input_data = numpy.ascontiguousarray(input_data)  # [H, W, C] BGR

        face_detection = report.get("face_detection", [])

        height, width = input_data.shape[:2]
        face_pose = []
        for the_detection in face_detection:
            x_min, y_min, x_max, y_max = the_detection["xyxy"]
            left, top, right, bottom = _expand_bbox(x_min, y_min, x_max, y_max, self.__bbox_expand, width, height)
            roi = input_data[top:bottom, left:right]
            pitch, yaw, roll = self.__estimate(roi)
            face_pose.append({"pitch": pitch, "yaw": yaw, "roll": roll})

        return {
            "face_pose": face_pose,
        }


class Package(api.Package):
    def create(
        self,
        *,
        models: list[api.UsageModel],
        parameters: dict[str, Any],
        device: api.Device | None,
        **kwargs: Any,
    ) -> Instance:
        assert len(models) >= 1, api.MissingModelError("At least one model required")

        bbox_expand = float(parameters.get("bbox_expand", 0.2))

        model_path = models[0].cache()
        return Instance(
            model_path,
            api.Device("cpu") if device is None else device,
            bbox_expand=bbox_expand,
        )


def load() -> api.Package:
    return Package()


def main():
    pass


if __name__ == "__main__":
    main()
