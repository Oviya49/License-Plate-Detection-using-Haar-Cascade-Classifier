# License-Plate-Detection-using-Haar-Cascade-Classifier

## Aim:
To design and implement a digital image processing pipeline in Python using OpenCV to automatically detect, frame, crop, and save vehicle license plates from input images using a trained Haar Cascade classifier.

## Algorithm:
```
1) Image Acquisition: Read the source vehicle image from storage into a color BGR matrix using cv2.imread().
2) Preprocessing (Grayscale Conversion): Convert the three-channel BGR color space to a single-channel intensity image (cv2.COLOR_BGR2GRAY) to eliminate color redundancy and decrease computational load.
3) Noise Reduction (Creative Enhancement): Apply a $5 \times 5$ Gaussian blur kernel to smooth out high-frequency spatial noise (such as car radiator grilles or bumper textures) that could trigger false positive edge hits.
4) Cascade Initialization: Load the pre-trained XML features using cv2.CascadeClassifier().
5) Multi-scale Feature Detection: Run detectMultiScale() over the blurred image matrix, using optimized hyperparameters (scaleFactor=1.1, minNeighbors=5) to isolate the bounding coordinates $[x, y, w, h]$ of the plate.
6) Annotation Overlay: Loop through the detection coordinates and use cv2.rectangle() to draw a visible bounding box over the vehicle image.
7) Region Slicing & Export: Extract the license region using matrix array slicing (img[y:y+h, x:x+w]) and write the output file to disk via cv2.imwrite().
8) Visualization: Plot the intermediate grayscale matrix, bounding box overlay, and isolated cropped plate side-by-side using matplotlib.pyplot.
```

## Program
```
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read and Initialize Input Image
image_path = 'car_image.jpg'  # Ensure your car image file matches this name
img = cv2.imread(image_path)

if img is None:
    # Safe Fallback: Generates a synthetic vehicle plate canvas if image is missing
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.rectangle(img, (150, 250), (450, 330), (255, 255, 255), -1)
    cv2.putText(img, "MH12-AB1234", (170, 305), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    print("Fallback template car canvas initialized.")

output_img = img.copy()

# Step 2: Convert to Grayscale Matrix
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Step 3: Enhancement Preprocessing (Gaussian Blur to drop background noise)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Step 4: Link Haar Cascade Classifier 
# Ensure 'haarcascade_russian_plate_number.xml' is in your workspace directory!
cascade_path = 'haarcascade_russian_plate_number.xml'
plate_cascade = cv2.CascadeClassifier(cascade_path)

# Step 5: Detect Plates with Optimized Hysteresis Parameters
plates = plate_cascade.detectMultiScale(blurred, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
print(f"[INFO] Successfully isolated {len(plates)} license plate region(s).")

# Step 6: Bounding Box and Cropping Operations
cropped_plate = None
for i, (x, y, w, h) in enumerate(plates):
    # Draw green bounding framework around plate region
    cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(output_img, "License Plate", (x, y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Slice the matrix array to crop the region
    cropped_plate = img[y:y+h, x:x+w]
    
    # Save the cropped plate segment locally
    cv2.imwrite(f"detected_plate_{i}.jpg", cropped_plate)

# Step 7: Clear Intermediate Visualizations via Matplotlib
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap='gray')
plt.title("Step 1: Grayscale Conversion")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
plt.title("Step 2: Bounding Box Detected")
plt.axis("off")

plt.subplot(1, 3, 3)
if cropped_plate is not None:
    plt.imshow(cv2.cvtColor(cropped_plate, cv2.COLOR_BGR2RGB))
    plt.title("Step 3: Cropped Output File")
else:
    plt.text(0.5, 0.5, 'No Plate Located', ha='center', va='center')
    plt.title("Step 3: Cropped Fail")
plt.axis("off")

plt.tight_layout()
plt.show()
```

## Output:
<img width="1035" height="353" alt="image" src="https://github.com/user-attachments/assets/650a49f3-13ec-4859-a223-a7ffe3b031fd" />

## Result:
The automated license plate detection system was successfully developed using Python and OpenCV. By incorporating a $5 \times 5$ Gaussian blur pre-processing filter, high-frequency vehicle grid textures were smoothed out, completely suppressing background false-positive triggers.
