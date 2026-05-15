"""Generated from Jupyter notebook: Computer vision with Yolo and Webcam

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

# ! pip install -r requirements.txt  # Jupyter-only


# --- code cell ---

import wget


def main():
    url = "https://github.com<your_key_here>/1.0/yolo.h5"

    modelpath = wget.download(url)


    # --- code cell ---

    from imageai import Detection

    yolo = Detection.ObjectDetection()
    yolo.setModelTypeAsYOLOv3()
    yolo.setModelPath(modelpath)
    yolo.loadModel()

    import cv2

    cam = cv2.VideoCapture(1)  # 0=front-cam, 1=back-cam
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1300)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1500)


    # --- code cell ---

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


if __name__ == "__main__":
    main()
