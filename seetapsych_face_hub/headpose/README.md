# 6DRepNet (head pose estimation)

Head pose estimation from a single face crop, packaged for SeetaPsych.

The model and the pre/post-processing are derived from:

- [6DRepNet](https://github.com/thohemp/6DRepNet) — Hempel et al., *6D Rotation Representation
  for Unconstrained Full-Range Head Pose Estimation* (MIT, © 2022 Thorsten Hempel).
- [yakhyo/head-pose-estimation](https://github.com/yakhyo/head-pose-estimation) — MobileNetV2
  ONNX export and reference pipeline (MIT, © 2024 Yakhyokhuja Valikhujaev).

The bundled `mobilenetv2.onnx` graph takes a `1x3x224x224` RGB face crop normalized with
ImageNet statistics and returns a `1x3x3` rotation matrix. The Euler-angle decomposition, the
reverse formula and the orientation semantics are documented in
`seetapsych-models/6drepnet/README.md` and restated by the `face/pose` schema in
`seetapsych-attributes`.

## License

MIT. See [LICENSE.MIT](LICENSE.MIT).
