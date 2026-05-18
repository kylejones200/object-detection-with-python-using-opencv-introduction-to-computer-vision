# Object Detection with Python using OpenCV Introduction to computer vision

Published: 2023-10-24
Medium: [https://medium.com/@kyle-t-jones/object-detection-with-python-using-opencv-introduction-to-computer-vision-74508c39191d](https://medium.com/@kyle-t-jones/object-detection-with-python-using-opencv-introduction-to-computer-vision-74508c39191d)

## Business context

Object detection is a computer vision task that involves detecting and localizing objects within an image. This task is of great importance in many applications such as self-driving cars, surveillance systems, and object recognition. OpenCV is an open-source computer vision library that provides a variety of functions to perform object detection tasks.

OpenCV provides a variety of object detection algorithms that use different techniques such as feature-based, template matching, and deep learning-based approaches. Some of the popular object detection algorithms provided by OpenCV are:

- Cascade Classifier - HOG (Histogram of Oriented Gradients) Detector - DNN (Deep Neural Network) based Detector

## About

Runnable demos from `article.md`: Haar cascades, HOG pedestrians, Harris corners, SIFT/ORB keypoints, and ORB matching. Sample images download automatically on first run.

## Run

```bash
uv sync
uv run opencv-demos
```

Override which demos run:

```bash
uv run opencv-demos --demos cascade hog
uv run opencv-demos --config path/to/config.yaml
```

Headless (save figures only, no GUI windows):

```bash
# config.local.yaml
# output:
#   show_figures: false
#   save_figures: true
uv run opencv-demos
```

## Configuration

| File | Purpose |
|------|---------|
| `config.yaml` | Demos to run, asset paths, detector parameters, output settings |
| `config.local.yaml` | Optional gitignored overrides (see `config.local.yaml.example`) |

Edit `config.yaml` to change:

- `demos` — list of `cascade`, `hog`, `harris`, `sift`, `orb`, `match`
- `assets.dir` — where downloaded images are stored
- `detection.*` — cascade/HOG/Harris/ORB parameters
- `output.figures_dir`, `save_figures`, `show_figures`

## Files

| File | Purpose |
|------|---------|
| `src/opencv_demos/` | Config-driven demo package |
| `object_detection_with_opencv.py` | Thin wrapper around `opencv-demos` |
| `yolo object detection with computer vision.py` | Separate YOLO webcam notebook export |
| `article.md` | Original Medium export |

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).