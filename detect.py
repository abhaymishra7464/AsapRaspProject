
import cv2
import os

MODEL_PATH = "models/MobileNetSSD_deploy.caffemodel"
CONFIG_PATH = "models/MobileNetSSD_deploy.prototxt"
IMAGE_PATH = "input/test.jpg"
OUTPUT_PATH = "output/result.jpg"

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

CONFIDENCE_THRESHOLD = 0.5

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model weights not found!")

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError("Model configuration not found!")

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError("Input image not found!")

print("Loading MobileNet SSD model...")

net = cv2.dnn.readNetFromCaffe(
    CONFIG_PATH,
    MODEL_PATH
)

print("Model loaded successfully!")

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise ValueError("Unable to read input image!")

(h, w) = image.shape[:2]

blob = cv2.dnn.blobFromImage(
    image,
    0.007843,
    (300, 300),
    127.5
)

net.setInput(blob)

print("Detecting objects...")

detections = net.forward()

count = 0

for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > CONFIDENCE_THRESHOLD:

        class_id = int(detections[0, 0, i, 1])

        if class_id <= 0 or class_id >= len(CLASSES):
            continue

        box = detections[0, 0, i, 3:7] * [
            w, h, w, h
        ]

        (startX, startY, endX, endY) = box.astype("int")

        startX = max(0, startX)
        startY = max(0, startY)
        endX = min(w - 1, endX)
        endY = min(h - 1, endY)

        label = CLASSES[class_id]

        text = f"{label}: {confidence * 100:.2f}%"

        cv2.rectangle(
            image,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            text,
            (startX, max(startY - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

        count += 1

        print(text)

os.makedirs("output", exist_ok=True)

cv2.imwrite(OUTPUT_PATH, image)

print("--------------------------------")
print("Detection completed!")
print("Total objects detected:", count)
print("Output saved at:", OUTPUT_PATH)



cv2.imshow("MobileNet SSD - Object Detection", image)

print("Press any key to close the image window.")

cv2.waitKey(0)
cv2.destroyAllWindows()