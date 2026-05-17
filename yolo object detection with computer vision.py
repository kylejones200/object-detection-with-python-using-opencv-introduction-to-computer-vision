"""Generated from Jupyter notebook: Computer vision with Yolo and Webcam

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import wget


def main():
    url = "https://github.com<your_key_here>/1.0/yolo.h5"
    modelpath = wget.download(url)
    from imageai import Detection

    yolo = Detection.ObjectDetection()
    yolo.setModelTypeAsYOLOv3()
    yolo.setModelPath(modelpath)
    yolo.loadModel()
    import cv2

    cam = cv2.VideoCapture(1)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1300)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1500)
    while True:
        ret, img = cam.read()
        img, preds = yolo.detectCustomObjectsFromImage(
            input_image=img,
            custom_objects=None,
            input_type="array",
            output_type="array",
            minimum_percentage_probability=70,
            display_percentage_probability=False,
            display_object_name=True,
        )
        cv2.imshow("", img)
        if cv2.waitKey(1) & 255 == ord("q") or cv2.waitKey(1) == 27:
            break
    cam.release()
    cv2.destroyAllWindows()


def main() -> None:
    main()


if __name__ == "__main__":
    main()
