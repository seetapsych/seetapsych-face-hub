# SeetaPsych Face Hub

> Community open-source face modules for SeetaPsych

[简体中文](README_CN.md) | English

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](pyproject.toml)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

## Usage

This project is already included in the seetapsych-lib default configuration. Download and use it via `seetapsych-manager download`.

For usage, refer to [SeetaPsych](https://github.com/seetapsych/seetapsych-lib).

You can additionally add this algorithm module using the following methods.

### WebUI

Run `seetapsych-webui` with the `--dirs` argument to use it.

```
seetapsych-webui --files seetapsych_face_hub/modules/insightface/retinaface.yml
```

### Programmatic Usage

Add the following code in your program to use this algorithm module.
```python
from seetapsych_lib.runtime.factory import Factory
from seetapsych_lib.runtime.pipeline import Pipeline

factory = Factory()
factory.load_file_modules("seetapsych_face_hub/modules/insightface/retinaface.yml")

pipeline = Pipeline(factory, ...)

pipeline.add_attributes("face/detection")
```

For complete end-to-end examples with visualization, see:

* [examples/image_retinaface.py](examples/image_retinaface.py) — static-image face detection + 5-point landmarks via InsightFace RetinaFace.
* [examples/image_mediapipe.py](examples/image_mediapipe.py) — static-image face detection + 468-point 3D mesh via MediaPipe Tasks.
* [examples/image_arcface.py](examples/image_arcface.py) — static-image RetinaFace + 512-dim ArcFace embedding with voiceprint-style spectrum visualization.
* [examples/image_headpose.py](examples/image_headpose.py) — static-image RetinaFace + 6DRepNet head pose with X/Y/Z axis and pitch/yaw/roll overlay.
* [examples/camera_selection.py](examples/camera_selection.py) — live-camera face detection + PID-based target selection & tracking.

### Module Catalog

| Module YML | Packages |
|---|---|
| [insightface/retinaface.yml](seetapsych_face_hub/modules/insightface/retinaface.yml) | FaceDetection-RetinaFace(InsightFace) |
| [insightface/arcface.yml](seetapsych_face_hub/modules/insightface/arcface.yml) | FaceFeature-ArcFace(InsightFace) |
| [mediapipe.yml](seetapsych_face_hub/modules/mediapipe.yml) | FaceDetection-MediaPipe, FaceMesh-MediaPipe |
| [headpose.yml](seetapsych_face_hub/modules/headpose.yml) | FacePose-6DRepNet |
| [retinaface.yml](https://github.com/seetapsych/seetapsych-face-hub/blob/main/seetapsych_face_hub/modules/retinaface.yml) | FaceDetection-RetinaFace(PyTorch) |

### InsightFace (RetinaFace)

> InsightFace Buffalo RetinaFace detector: face bounding box + 5-point landmark detection with 500M / 2.5G / 10G FLOPs model variants.

<div align="center" id="figure-retinaface-result">
  <img src="assets/example-retinaface.jpg" alt="InsightFace RetinaFace visualization of face boxes, confidence and 5-point landmarks on a sample portrait" height="480"/>
  <p><em><strong>Figure 1.</strong> InsightFace RetinaFace output visualization — detected faces, confidence scores, and 5-point landmarks.</em></p>
</div>

Module config: [insightface/retinaface.yml](seetapsych_face_hub/modules/insightface/retinaface.yml)

| Package Name | Provides Attributes | Requires Attributes |
|---|---|---|
| FaceDetection-RetinaFace(InsightFace) | `face/detection`, `face/landmarks` | *(none)* |

**Description**: InsightFace RetinaFace detecting face boxes + 5-point landmarks with configurable input size; 3 accuracy/speed model tiers

**Parameters**

| Name | Type | Default | Description & Tuning |
|---|---|---|---|
| input_size | number[] | [640, 640] | Network input [width, height] in pixels. Larger sizes improve small-face recall but slow inference. Square inputs are recommended. |

**Models**

| Name | Recommended | Notes |
|---|---|---|
| det_500m.onnx | ✓ | |
| det_2.5g.onnx | | |
| det_10g.onnx | | |

**Output Attributes**
- `face/detection` — [spec](https://github.com/seetapsych/seetapsych-attributes#facedetection).
- `face/landmarks` — [spec](https://github.com/seetapsych/seetapsych-attributes#facelandmarks).

### InsightFace (ArcFace)

> InsightFace Buffalo face feature extraction via ArcFace models producing L2-normalized 512-dim embeddings.

<div align="center" id="figure-arcface-result">
  <img src="assets/example-arcface.jpg" alt="InsightFace ArcFace visualization of RetinaFace detections alongside a vertical voiceprint-style 512-dim embedding spectrum" height="480"/>
  <p><em><strong>Figure 2.</strong> InsightFace ArcFace output visualization — detected face and vertical voiceprint-style 512-dim embedding spectrum with sign-magnitude heat bars.</em></p>
</div>

Module config: [insightface/arcface.yml](seetapsych_face_hub/modules/insightface/arcface.yml)

| Package Name | Provides Attributes | Requires Attributes |
|---|---|---|
| FaceFeature-ArcFace(InsightFace) | `face/feature` | `face/landmarks` |

**Description**: Extract L2-normalized 512-dim face embeddings for recognition, clustering, or similarity search from 5-point aligned faces

**Parameters**: *(none)*

**Models**

| Name | Recommended | Notes |
|---|---|---|
| w600k_r50.onnx | ✓ | |
| w600k_mbf.onnx | | |

**Output Attributes**
- `face/feature` — [spec](https://github.com/seetapsych/seetapsych-attributes#facefeature).

### MediaPipe

> MediaPipe Tasks face detection and 468-point 3D face mesh landmarking via BlazeFace short/full-range models.

<div align="center" id="figure-mediapipe-result">
  <img src="assets/example-mediapipe.jpg" alt="MediaPipe Tasks visualization of detected face box and 468-point 3D face mesh landmarks on a sample portrait" height="480"/>
  <p><em><strong>Figure 3.</strong> MediaPipe Tasks output visualization — face detection bbox and 468-point 3D FaceMesh landmarks.</em></p>
</div>

Module config: [mediapipe.yml](seetapsych_face_hub/modules/mediapipe.yml)

| Package Name | Provides Attributes | Requires Attributes |
|---|---|---|
| FaceDetection-MediaPipe | `face/detection` | *(none)* |
| FaceMesh-MediaPipe | `face/mesh` | `face/detection` |

#### Package: FaceDetection-MediaPipe

**Description**: Face bounding box detection via MediaPipe BlazeFace detector with short/full-range/sparse model variants

**Parameters**

| Name | Type | Default | Description & Tuning |
|---|---|---|---|
| running_mode | selection (IMAGE, VIDEO, LIVE_STREAM) | IMAGE | Task execution mode. IMAGE for single static frames; VIDEO/LIVE_STREAM for time-series smoothing across frames. |
| min_detection_confidence | number | 0.5 | Minimum confidence score for a detection box to be returned. Lower values catch more faces at the cost of false positives. |
| min_suppression_threshold | number | 0.3 | IoU threshold for non-maximum suppression. Higher values keep more overlapping boxes; lower values prune aggressively. |

**Models**

| Name | Recommended | Notes |
|---|---|---|
| blaze_face_full_range.tflite | ✓ | |
| blaze_face_full_range_sparse.tflite | | |
| blaze_face_short_range.tflite | | |

**Output Attributes**
- `face/detection` — [spec](https://github.com/seetapsych/seetapsych-attributes#facedetection).

#### Package: FaceMesh-MediaPipe

**Description**: 468-point normalized 3D face mesh landmark extraction from detected face boxes with optional blendshapes and pose matrices

**Parameters**

| Name | Type | Default | Description & Tuning |
|---|---|---|---|
| running_mode | selection (IMAGE, VIDEO, LIVE_STREAM) | IMAGE | Task execution mode. VIDEO/LIVE_STREAM enable temporal landmark smoothing when num_faces = 1. |
| num_faces | integer | 1 | Maximum number of faces to landmark simultaneously. Smoothing is only active when num_faces is 1. |
| min_face_detection_confidence | number | 0.5 | Minimum confidence for the built-in face detector to succeed when initializing landmark placement. |
| min_face_presence_confidence | number | 0.5 | Minimum confidence that a face is present in the frame before landmark output; filters intermittent dropouts in video. |
| min_tracking_confidence | number | 0.5 | Minimum tracking confidence to reuse the last known face position vs. re-running full detection. Higher values reduce drift but trigger re-detection more often. |
| output_face_blendshapes | boolean | false | Whether to output 52 face blendshape coefficients for 3D avatar/AR rendering. Adds minor compute overhead. |
| output_facial_transformation_matrixes | boolean | false | Whether to output 4x4 facial pose transformation matrices for rigid head pose estimation. |

**Models**

| Name | Recommended | Notes |
|---|---|---|
| face_landmarker.task | ✓ | |

**Output Attributes**
- `face/mesh` — [spec](https://github.com/seetapsych/seetapsych-attributes#facemesh).

### 6DRepNet (Head Pose)

> 6DRepNet single-image head pose estimation: per-face pitch, yaw and roll Euler angles decomposed from a regressed 3D rotation matrix.

<div align="center" id="figure-headpose-result">
  <img src="assets/example-headpose.jpg" alt="6DRepNet head pose visualization of a face box, X/Y/Z pose axes and pitch/yaw/roll angle label on a sample portrait" height="480"/>
  <p><em><strong>Figure 4.</strong> 6DRepNet head pose output visualization — face box, X (red) / Y (green) / Z (blue) rotation axes at the face center, and the pitch/yaw/roll angles in degrees.</em></p>
</div>

Module config: [headpose.yml](seetapsych_face_hub/modules/headpose.yml)

| Package Name | Provides Attributes | Requires Attributes |
|---|---|---|
| FacePose-6DRepNet | `face/pose` | `face/detection` |

**Description**: Regress a 6D rotation representation from each detected face crop and decompose it into pitch/yaw/roll Euler angles in degrees

**Parameters**

| Name | Type | Default | Description & Tuning |
|---|---|---|---|
| bbox_expand | number | 0.2 | Face-box expansion ratio applied before cropping the head. Larger values include more of the head (hair, chin) but may admit background; smaller values crop tighter to the detector box. |

**Models**

| Name | Recommended | Notes |
|---|---|---|
| mobilenetv2.onnx | ✓ | MobileNetV2 backbone, 224×224 input |

**Output Attributes**
- `face/pose` — [spec](https://github.com/seetapsych/seetapsych-attributes#facepose). Angles are documented against `R = Rz(roll) @ Ry(yaw) @ Rx(pitch)`; `R` is not returned but can be rebuilt from the angles. Orientation semantics (verified on real face crops): positive pitch looks up, positive yaw turns the face toward the image left, positive roll tilts clockwise.

## References

- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide)
- [InsightFace](https://github.com/deepinsight/insightface)
- [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)
- [6DRepNet](https://github.com/thohemp/6DRepNet)
- [head-pose-estimation](https://github.com/yakhyo/head-pose-estimation)
