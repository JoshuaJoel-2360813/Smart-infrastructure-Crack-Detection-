from ultralytics import YOLO
import cv2
import os

def test_model():

    image_folder = r"H:\My Drive\Notes\6th sem\Drone\crack detection-20260218T035536Z-1-001\crack detection\images"
    model_path = r"H:\My Drive\Notes\6th sem\Drone\crack detection-20260218T035536Z-1-001\crack detection\best.pt"
    output_folder = r"H:\My Drive\Notes\6th sem\Drone\crack detection-20260218T035536Z-1-001\crack detection\results"

    os.makedirs(output_folder, exist_ok=True)

    print("Images found:", os.listdir(image_folder))

    print("Loading model...")
    model = YOLO(model_path)

    for filename in os.listdir(image_folder):

        if filename.lower().endswith((".jpg", ".png", ".jpeg")):

            image_path = os.path.join(image_folder, filename)
            print(f"\nProcessing: {filename}")

            image = cv2.imread(image_path)

            results = model(image, conf=0.25)
            boxes = results[0].boxes
            names = model.names

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                cv2.rectangle(image, (x1, y1), (x2, y2), (0,255,0), 2)
                label = f"{names[cls]} {conf:.2f}"

                cv2.putText(image, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, image)

            print(f"Saved: {output_path}")

    print("\nALL IMAGES PROCESSED")

if __name__ == "__main__":
    test_model()
