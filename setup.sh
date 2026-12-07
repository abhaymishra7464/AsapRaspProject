
#!/bin/bash

set -e

echo "=================================="
echo " MobileNet SSD - Raspberry Pi Setup"
echo "=================================="

echo "Updating package lists..."
sudo apt-get update

echo "Installing OpenCV..."
sudo apt-get install -y python3-opencv

echo "Verifying OpenCV installation..."

python3 -c "import cv2; print('OpenCV Version:', cv2.__version__)"

python3 -c "import cv2; assert hasattr(cv2.dnn, 'readNetFromCaffe'), 'Caffe support missing'; print('Caffe DNN support: Available')"

echo "=================================="
echo "Setup completed successfully!"
echo "Run: python3 detect.py"
echo "=================================="
