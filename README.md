# Real-time Vehicle Tracking and Counting using YOLOv8 + OpenCV

## Project Overview
This project uses **YOLOv8** for real-time vehicle tracking and counting. It detects vehicles (cars, trucks, buses, motorcycles, and bicycles) from a video stream, tracks their movements, and counts how many vehicles of each type are detected.

The system works by processing each frame of the video, identifying vehicles, and keeping track of their movements to calculate real-time counts.

## 📊 Original Traffic Video

https://github.com/user-attachments/assets/7f148539-449a-4fe1-9818-e03a0395d8d7

## 🧠 AI Model (YOLOv8)
The trained **YOLOv8** model file (`yolov8m.pt`) is used for vehicle detection. The model is trained on a custom dataset of vehicle types (car, truck, bus, motorcycle, and bicycle).

👉 [**Click Here to Download the yolov8m.pt Model**](https://drive.google.com/file/d/1zCbo6KP44vJoSWQAhoBTNx4Te4-rJe8U/view?usp=sharing)

## 🛠️ How It Works
1. **Video Input:** A video file (e.g., `test6.mp4`) is processed frame by frame.
2. **Vehicle Detection:** YOLOv8 detects vehicles (cars, trucks, etc.) within each frame.
3. **Tracking & Counting:** The system tracks each detected vehicle across frames, assigning unique IDs and counting occurrences of different vehicle types (car, truck, bus, etc.).

## 💻 Tech Stack
- **Python:** YOLOv8, OpenCV, NumPy.
- **AI Model:** YOLOv8 (Ultralytics).
- **Vehicle Counting:** Custom logic based on object IDs and vehicle types.
- **Libraries:** `cv2`, `ultralytics`, `ctypes`.

## 🚀 How to Run
1. Install Python libraries:
   ```bash
   pip install ultralytics opencv-python numpy
 2. Download the yolov8m.pt model from the link above and place it in the folder.
 3. Download the test video (test6(originalvedio).mp4) and place it in the project folder.
 4. Run the script:
      python track_stable.py
 5. The output will be saved as output.mp4 and also displayed in a window showing vehicle tracking and counts.
    
https://github.com/user-attachments/assets/0f285d4e-9605-4301-a5ae-45582b8c5cf0


