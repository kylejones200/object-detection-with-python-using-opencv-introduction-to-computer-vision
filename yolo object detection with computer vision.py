"""Generated from Jupyter notebook: Computer vision with Yolo and Webcam

Magics and shell lines are commented out. Run with a normal Python interpreter."""
from imageai import Detection
import cv2
import wget


def notebook_step_002() -> None:
    url = 'https://github.com<your_key_here>/1.0/yolo.h5'

    modelpath = wget.download(url)


def notebook_step_003() -> None:
    yolo = Detection.ObjectDetection()

    yolo.setModelTypeAsYOLOv3()

    yolo.setModelPath(modelpath)

    yolo.loadModel()

    cam = cv2.VideoCapture(1)

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1300)

    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1500)


def read_frames() -> None:
    while True:
        ## read frames
        ret, img = cam.read()
        ## predict yolo
        img, preds = yolo.detectCustomObjectsFromImage(
            input_image=img,
            custom_objects=None,
            input_type="array",
            output_type="array",
            minimum_percentage_probability=70,
            display_percentage_probability=False,
            display_object_name=True,
        )
        ## display predictions
        cv2.imshow("", img)
        ## press q or Esc to quit
        if (cv2.waitKey(1) & 0xFF == ord("q")) or (cv2.waitKey(1) == 27):
            break
    ## close camera
    cam.release()
    cv2.destroyAllWindows()


def main() -> None:
    notebook_step_002()
    notebook_step_003()
    read_frames()

if __name__ == "__main__":
    main()
