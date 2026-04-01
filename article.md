# Object Detection with Python using OpenCV: Introduction to computer vision Object detection is a computer vision task that involves detecting and
localizing objects within an image. This task is of great...

### Object Detection with Python using OpenCV: Introduction to computer vision
Object detection is a computer vision task that involves detecting and
localizing objects within an image. This task is of great importance in
many applications such as self-driving cars, surveillance systems, and
object recognition. OpenCV is an open-source computer vision library
that provides a variety of functions to perform object detection tasks.


<figcaption>Photo by <a
href="https://unsplash.com/@sharegrid?utm_source=medium&amp;utm_medium=referral"
class="markup--anchor markup--figure-anchor"
data-href="https://unsplash.com/@sharegrid?utm_source=medium&amp;utm_medium=referral"
rel="photo-creator noopener" target="_blank">ShareGrid</a> on <a
href="https://unsplash.com?utm_source=medium&amp;utm_medium=referral"
class="markup--anchor markup--figure-anchor"
data-href="https://unsplash.com?utm_source=medium&amp;utm_medium=referral"
rel="photo-source noopener" target="_blank">Unsplash</a></figcaption>


OpenCV provides a variety of object detection algorithms that use
different techniques such as feature-based, template matching, and deep
learning-based approaches. Some of the popular object detection
algorithms provided by OpenCV are:

- **Cascade Classifier**
- **HOG (Histogram of Oriented Gradients) Detector**
- **DNN (Deep Neural Network) based Detector**

**Cascade Classifier:** Cascade classifier is a traditional computer
vision-based algorithm for object detection. It uses a Haar-like
feature-based approach to detect objects. The algorithm involves
training a classifier on positive and negative samples of the object to
be detected. The trained classifier is then used to scan the input image
and detect the object by matching the Haar-like features.

**HOG Detector:** HOG detector is a feature-based algorithm that uses
the Histogram of Oriented Gradients (HOG) features to detect objects.
HOG features capture the local structure of an image and are invariant
to changes in lighting and contrast. The algorithm involves training a
classifier on positive and negative samples of the object to be
detected. The trained classifier is then used to scan the input image
and detect the object by matching the HOG features.

**DNN based Detector:** DNN based detector is a deep learning-based
algorithm that uses a pre­ trained neural network to detect objects. The
neural network is trained on a large dataset of images and can detect
objects with high accuracy. The algorithm involves loading the pre­
trained neural network and using it to detect objects in the input
image.

Let's take an example of object detection using the Cascade Classifier
algorithm in OpenCV. We will detect faces in an input image using the
pre-trained face detection cascade classifier.

First, we need to import the required libraries and load the pre-trained
cascade classifier.

```python
import matplotlib.pyplot as plt
# read the input image
img = cv2.imread('Facial_Images/ChildFacel.jpg')

# convert the image to grayscale
gray= cv2.cvtColor(img, cv2.COLOR_BGR2GRAV) fig, axs = plt.subplots(l, 2)
# Display the RGB and BGR images in subplots
axs[0].imshow(img) axs[0].set_title('Original Image') axs[l].imshow(gray) axs[l].set_title('Gray Image')


# Hide x and y ticks for all subplots
for ax in axs.flat: 
  ax.set_xticks([]) 
  ax.set_yticks([])

# Display the subplots
plt.show()
```


Now we can detect faces in the inpute image by using the
detectMultiScale() function of the cascade classifier.

```python
import cv2
# Load the pre-trained cascade classifier for face detection
face_cascade = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')
```

Next, we need to read the input image and convert it to grayscale.

Finally, we can draw rectangles around the detected faces in the input
image using the rectangle() function.

``` 
# draw rectangles around the detected faces in the input image

for (x, y, w, h) in faces:
  cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# display the output image
plt.imshow(img) 
pH.show()
```


The rectangle() function takes the input image, the top-left and
bottom-right corners of the rectangle, the color of the rectangle, and
the thickness of the rectangle as input.

The library provides a range of functions and algorithms for object
detection, including the HOG detector and DNN-based detector. Each
algorithm has its own advantages and disadvantages, and the choice of
algorithm depends on the specific application requirements.

### HOG: Histogram of Oriented Gradients
Here's an example of object detection using the HOG detector algorithm
in OpenCV. We will detect pedestrians in an input image using the
pre-trained pedestrian detection HOG classifier.

First, we need to load the pre-trained HOG classifier.

```python
import cv2
import matplotlib.pyplot as plt

# Load the pre-trained HOG classifier for pedestrian detection

hog= cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
# read the input image
img = cv2.imread('Facial_Images/Pedestrian_l.jpg') plt.imshow(img)
plt.show()
```


``` 
# detect pedestrians in the input image
pedestrians, weights= hog.detectMultiScale(img, winStride=(8,8), padding=(32,32), sc,

# draw rectangles around the detected pedestrians in the input image
for (x, y, w, h) in pedestrians:
  cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# display the output image 
plt.imshow(img) 
plt.show()
```


The rectangle() function takes the input image, the top-left and
bottom-right corners of the rectangle, the color of the rectangle, and
the thickness of the rectangle as input.

In conclusion, OpenCV provides a variety of algorithms for object
detection, each with its own strengths and weaknesses. By selecting the
appropriate algorithm and tuning its parameters, we can detect objects
in images with high accuracy and efficiency.

**Extracting Image Features:**

Extracting and describing image features is a critical step in many
computer vision applications such as object detection, image matching,
and image retrieval. Here are the steps for extracting and describing
image features using techniques such as Harris corners, SIFT, and SURF:

### Harris Corner Detection:
Harris corner detection is a technique for detecting the corners or key
points in an image. These key points are important for feature matching
and object recognition. Here are the steps for Harris corner detection:

• Compute the gradient of the image using the Sobel operator.

• Compute the second-moment matrix of the gradient values in a small
window around each pixel.

• Compute the Harris response function for each pixel using the
second-moment matrix.

• Threshold the Harris response function to obtain a set of corner
points.

**Syntax:** cv2.cornerHarris(src, dest, blockSize, kSize, freeParameter,
borderType)

**Parameters:**

• src --- Input Image (Single-channel, 8-bit or floating-point)

• dest --- Image to store the Harris detector responses. Size is same as
source image

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread('Facial_Images/ChessBrown.jpg')


# Convert the image to grayscale
gray= cv2.cvtColor(img, cv2.COLOR_BGR2GRAV)

# modify the data type
# setting to 32-bit floating point
gray= np.float32(gray)

# apply the cv2.cornerHarris method
# to detect the corners with appropriate
# values as input parameters
dest = cv2.cornerHarris(gray, 2, 5, 0.07)

# Results are marked through the dilated corners
dest = cv2.dilate(dest, None)

# Reverting back to the original image,
# with optimal threshold value
img[dest > 0.01 * dest.max()]=[0, 0, 255]


# Display the image 
plt.imshow(img) 
plt.show()
```


### SIFT (Scale-Invariant Feature Transform):
SIFT is a feature detection and description algorithm that is invariant
to scale and rotation changes. Here are the steps for SIFT feature
extraction and description:

• Compute the Difference of Gaussians (DoG) pyramid for the image.

• Find the extrema (maxima and minima) in the DoG pyramid.

• Eliminate the extrema that have low contrast or are poorly localized.

• Assign an orientation to each key point based on the gradient
directions in the image.

• Extract a 128-dimensional feature vector for each key point by
computing the gradient histograms around the key point.

### Practical Application
The Scale-Invariant Feature Transform (SIFT) algorithm is a powerful
feature extraction technique used in computer vision applications,
including object recognition and image matching. The main benefit of
using the SIFT algorithm is that it can robustly identify and match
image features despite changes in scale, rotation, illumination, and
affine distortion.

In OpenCV, Using the cv2.SIFT_create() function, we can initialize the
SIFT detector and use it to detect keypoint locations and extract
descriptors for those keypoints in an image.

The practical use of the SIFT algorithm in OpenCV can be seen in various
applications, such as:

- Object recognition and tracking: The SIFT algorithm can be used to
  detect and track objects in real-time, even in challenging
  environments with changing lighting conditions and partial
  occlusions
- image stitiching and panorama creation: SIFT features can be used ot
  match and stich multiple images together to create a seamless panormic
  image.
- 3d reconstruciotn: SIFT features can be used to match and align
  images of a scene taken from different viewpoitns which can then be
  used to generate a 3d reconstruction of the scene.
- image retrieval: the SIFT algorithm can be used to identify and
  retrieve similar images from a large database, based on their common
  features.

Overall, the SIFT algotiyhm probires a robuse and reliable way to
extract and match image features, making it a valuable tool for a wide
range of computer vision tasks.

Here's an example code snippet in python using OpenCV with SIFT.

```python
import cv2

# Load the image
img = cv2.imread('Facial_Images/Pedestrian_3.jpg')

# Convert the image to grayscale
gray= cv2.cvtColor(img, cv2.COLOR_BGR2GRAV)

# Initialize the SIFT detector
sift= cv2.SIFT_create()

# Detect and compute the keypoints and descriptors
keypoints, descriptors= sift.detectAndCompute(gray, None)

# Draw the keypoints on the image
img_keypoints = cv2.drawKeypoints(img, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS [

# Display the image 
plt.imshow(img_keypoints) 
plt.show()
```


**SIFT (Scale-Invariant Feature Transform)** and **SURF (Speeded Up
Robust Features)** are two popular feature detection and description
algorithms in computer vision, and they were both originally implemented
in OpenCV.

However, SIFT and SURF are **patented algorithms,** which means that
they are not free to use for commercial purposes. As a result, the
default installation of OpenCV no longer includes these algorithms.
Instead, you can use other feature detection and description algorithms
such as ORB or AKAZE.

If you still want to use SIFT or SURF in your non-commercial projects,
you can build OpenCV from source with the OPENCV \_ENABLE_NONFREE flag
enabled. This will include the SIFT and SURF algorithms in your
installation.

It's important to note that SIFT and SURF are not the most efficient
algorithms for feature detection and description, especially on large
datasets. Newer algorithms such as ORB and AKAZE are faster and more
accurate, and are free to use for commercial purposes.

**Oriented FAST and Rotated BRIEF (ORB)**

ORB (Oriented FAST and Rotated BRIEF), which is another popular feature
detection and description algorithm in OpenCV.

ORB is a feature extraction algorithm that combines the FAST keypoint
detector and BRIEF descriptor with additional features to enhance
performance. FAST is used to detect features from an image, with a
pyramid used to produce multiscale features. BRIEF descriptors are used
to describe the features detected by FAST, but BRIEF performs poorly
with rotation. To address this, ORB rotates the BRIEF according to the
orientation of the keypoints. By finding the rotation matrix of the
patch and rotating the BRIEF descriptor, ORB can obtain a rotated
version. FAST

(Features from Accelerated Segment Test) and BRIEF (Binary Robust
Independent Elementary Features). ORB is designed to be a fast and
efficient alternative to SIFT and SURF, and it is free to use for
commercial purposes.

The ORB algorithm is implemented in OpenCV's cv2.ORB_create() function.
Here's an example of how to use ORB to detect and describe features in
an image:

```python
 import cv2

# Load the image
img = cv2.imread('Facial_Images/Pedestrian_3.jpg')

# Initialize the ORB detector
orb= cv2.ORB_create()

# Detect and compute the keypoints and descriptors
keypoints, descriptors= orb.detectAndCompute(img, None)

# Draw the keypoints on the image
img = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0), flags=0)

# Display the image 
plt.imshow(img) 
plt.show()
```


In the code above, we first load an image using cv2.imread(). We then
initialize the ORB detector using cv2.ORB_create(). We detect and
compute the keypoints and descriptors using orb.detectAndCompute().
Finally, we draw the keypoints on the image using cv2.drawKeypoints()
and display the image using cv2.imshow().

**ORB:**

``` 
# the keypoints and then match the
# keypoints
matcher= cv2.BFMatcher()
matches= matcher.match(queryDescriptors,trainDescriptors)

# draw the matches to the final image
# containing both the images the drawMatches()
# function takes both images and keypoints 
# and outputs the matched query image with 
# its train image

final_img = cv2.drawMatches(query_img, queryKeypoints, 
  train_img, trainKeypoints, 
  mate final_img = cv2.resize(final_img, (1500,1000))
# Show the final image

plt.imshow(final_img) 
plt.show()
```


In computer vision, detecting keypoints refers to identifying the
specific points of interest in an image that can be used for further
processing or analysis. These points can be corners, edges, blobs or any
other feature that stands out in the image.

Once keypoints are detected, a descriptor is computed for each keypoint.
A descriptor is a numerical representation of the local image patch
surrounding the keypoint, which captures its visual characteristics.
Descriptors are used to match keypoints between different images or to
recognize objects in the scene.

In the given code, ORB algorithm is used to detect keypoints and compute
descriptors for both the query image and the train image. The keypoints
and descriptors are then matched using a BFMatcher to find the similar
regions between the two images. Finally, the matched keypoints are
visualized using the drawMatches function.

### Example video
This video shows an example of applying comptuer vision to a video in
real time. The site comes from Plotly and I use it as an illustration
for applying the same concepts we explored in this post.


<h1 id="an-error-occurred." class="message">An error occurred.</h1>

Unable to execute JavaScript.
::::::::By [Kyle Jones](https://medium.com/@kyle-t-jones) on
[October 24, 2023](https://medium.com/p/74508c39191d).

[Canonical
link](https://medium.com/@kyle-t-jones/object-detection-with-python-using-open-cv-introduction-to-computer-vision-74508c39191d)

Exported from [Medium](https://medium.com) on November 10, 2025.
