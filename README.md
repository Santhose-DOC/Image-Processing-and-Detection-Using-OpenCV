# Experiment 12 – Image Processing and Detection Using OpenCV

## Aim

To implement the following image-processing and computer-vision operations using Python and OpenCV:

1. Segment a Region of Interest (ROI) from an image using the bitwise AND operation.
2. Detect handwriting in an image using image preprocessing, Canny edge detection, and contour analysis.
3. Detect and label objects in an image using a pretrained MobileNet-SSD model.

## Procedure

### I) ROI Segmentation Using Bitwise AND

1. Import OpenCV, NumPy, and Matplotlib.
2. Read the input image using `cv2.imread()` and convert it from BGR to RGB for display.
3. Display the original image.
4. Select the Region of Interest using the coordinates `image[100:420, 200:550]`.
5. Create a blank mask with the same dimensions as the original image using `np.zeros_like()`.
6. Copy the selected ROI into the corresponding region of the mask.
7. Apply `cv2.bitwise_and()` to obtain the segmented ROI.
8. Convert the result to RGB and display it.

### II) Handwriting Detection in an Image

1. Import the required libraries and read the input image.
2. Convert the image from BGR to RGB for display.
3. Convert the original image to grayscale using `cv2.cvtColor()`.
4. Apply Gaussian blur with a `(5, 5)` kernel to reduce noise.
5. Apply Canny edge detection with thresholds `50` and `150`.
6. Find external contours using `cv2.findContours()`.
7. Filter contours by area, retaining contours with an area greater than `50`.
8. Draw a bounding rectangle around each retained contour.
9. Display the image with the detected handwriting regions.

### III) Object Detection with Labels Using MobileNet-SSD

1. Download and place the MobileNet-SSD configuration file (`deploy.prototxt`) and weights file (`mobilenet_iter_73000.caffemodel`) in the working folder.
2. Load the pretrained Caffe model using `cv2.dnn.readNetFromCaffe()`.
3. Define the class labels for the 20 object categories and the background.
4. Read the input image and obtain its height and width.
5. Create a DNN blob using `cv2.dnn.blobFromImage()` with a scale factor of `0.007843`, size `(300, 300)`, and mean value `127.5`.
6. Set the blob as the model input and perform a forward pass.
7. Examine the detections and retain those with confidence greater than `0.5`.
8. Extract the class label and bounding-box coordinates for each accepted detection.
9. Draw a rectangle and the corresponding object label on the image.
10. Display the final object-detection result.

## Program

### I) ROI Segmentation Using Bitwise AND

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the image and convert it to RGB
image = cv2.imread('my.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Select the Region of Interest
roi = image[100:420, 200:550]

# Create a blank mask and place the ROI on it
mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

# Apply bitwise AND
segmented_roi = cv2.bitwise_and(image, mask)

# Display the segmented ROI
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

### II) Handwriting Detection in an Image

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the image
image = cv2.imread('hand.png')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Reduce noise using Gaussian blur
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

# Detect edges using Canny
edges = cv2.Canny(blurred_image, 50, 150)

# Display Canny edges
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

# Find external contours
contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Draw bounding boxes around contours larger than 50 pixels
result_image = image.copy()
for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image, (x, y), (x + w, y + h), (0, 255, 0), 2
        )

# Display handwriting detection result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()
```

### III) Object Detection with Labels Using MobileNet-SSD

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load MobileNet-SSD configuration and weights
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Define class labels
class_labels = {
    0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird',
    4: 'boat', 5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat',
    9: 'chair', 10: 'cow', 11: 'diningtable', 12: 'dog',
    13: 'horse', 14: 'motorbike', 15: 'person',
    16: 'pottedplant', 17: 'sheep', 18: 'sofa',
    19: 'train', 20: 'tvmonitor'
}

# Read the input image
image = cv2.imread('group.png')
(h, w) = image.shape[:2]

# Convert image to RGB for display
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image, 0.007843, (300, 300), 127.5
)

# Run object detection
net.setInput(blob)
detections = net.forward()

# Draw boxes and labels for detections above the confidence threshold
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        index = int(detections[0, 0, i, 1])
        label = class_labels[index]
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        cv2.rectangle(
            image_rgb, (startX, startY), (endX, endY),
            (0, 255, 0), 2
        )
        cv2.putText(
            image_rgb, label, (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
        )

# Display the object-detection result
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```


## Output

### I) ROI Segmentation

### Original image 

<img width="342" height="434" alt="download" src="https://github.com/user-attachments/assets/86363f1a-701f-41d7-b8a7-c5ba3138e316" />



### Segmented ROI image are displayed.


<img width="296" height="410" alt="download" src="https://github.com/user-attachments/assets/544c28f4-d066-4a2f-a1e4-cdf11b58f82d" />


### II) Handwriting Detection

### Original image

<img width="489" height="410" alt="download" src="https://github.com/user-attachments/assets/806ed1f2-4290-49fd-ae36-3fb17f9d9975" />


### Canny Edge Detection output 

<img width="489" height="410" alt="download" src="https://github.com/user-attachments/assets/523d15fb-aaeb-451e-8673-bdadaf93f3b4" />


### Handwriting detection result with bounding boxes are displayed.


<img width="489" height="410" alt="download" src="https://github.com/user-attachments/assets/7d5d15c3-98b7-4be6-9714-df1bc875a54d" />



### III) Object Detection using MobileNet-SSD

### Detected objects are displayed with green bounding boxes and their corresponding class labels.


<img width="516" height="343" alt="download" src="https://github.com/user-attachments/assets/5ae6de4a-d8ff-484e-ba91-c631b5401b8c" />



## Result

The OpenCV programs for ROI segmentation using bitwise AND, handwriting-region detection using Canny edge detection and contour analysis, and object detection with labels using MobileNet-SSD were prepared. The installation-verification program was also included to check the OpenCV DNN and Caffe-loader availability.
