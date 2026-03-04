import cv2
import os
import time

# Parameters
save_dir = "calibration_images"
prefix = "chessboard_"
image_format = "jpg"
capture_interval = 1  # Capture every 1 second

# Create directory if not exists
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Open the camera
cap = cv2.VideoCapture(4)  # Change the index for a different camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    print("Error: Could not open the camera.")
    exit()

print("Starting automatic capture. Press 'q' in the camera window to quit.")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture image")
        break

    # Show the frame
    cv2.imshow("Camera", frame)

    # Save the image every second
    filename = f"{save_dir}/{prefix}{count}.{image_format}"
    cv2.imwrite(filename, frame)
    print(f"Saved {filename}")
    count += 1

    # Wait for 1 second
    time.sleep(capture_interval)

    # Allow quit by pressing 'q'
    if cv2.waitKey(2) & 0xFF == ord('q'):
        print("Exiting...")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
