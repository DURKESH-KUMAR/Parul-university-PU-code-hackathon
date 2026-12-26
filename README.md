# PU Code Hackathon: Object and Pose Detection

> A computer-vision project for the Parul University PU Code hackathon, using YOLOv5 and OpenPose.

A Tkinter window starts YOLOv5 object detection on a camera. The repository also includes human pose estimation with OpenCV and a Flask page that streams the camera.

## Files

- `epic.py` - launcher window that starts YOLOv5 detection
- `human-pose-estimation-opencv/openpose.py` - pose estimation for webcam, video or image
- `human-pose-estimation-opencv/toy.py` - Flask camera stream
- `human-pose-estimation-opencv/graph_opt.pb` - pre-trained pose model
- `human-pose-estimation-opencv/dance.mp4` - sample video
- `human-pose-estimation-opencv - Copy/` - duplicate of the folder above

## Getting started

```bash
git clone https://github.com/DURKESH-KUMAR/Parul-university-PU-code-hackathon.git
cd Parul-university-PU-code-hackathon
```

**Pose estimation**
```bash
pip install opencv-python numpy flask
cd human-pose-estimation-opencv
python openpose.py --input dance.mp4
```

**Object detection**
1. Install [YOLOv5](https://github.com/ultralytics/yolov5) and its requirements.
2. In `epic.py`, change the path to your own `detect.py`. Set `--source 0` for the default webcam.
3. Run `python epic.py`.

## License

The pose estimation code is under the Apache License 2.0. See the `LICENSE` file in its folder.

## Author

**Durkesh Kumar S** - [GitHub](https://github.com/DURKESH-KUMAR) | [LinkedIn](https://www.linkedin.com/in/durkeshkumar)
