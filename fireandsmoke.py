import cv2
from ultralytics import YOLO

# model = YOLO(r"C:\Users\janki\PycharmProjects\FinalProject\best.pt")
model = YOLO("best.pt")
# Model = YOLO("Models/best.pt")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    results = model(frame, conf=0.5)

    annotated_frame = results[0].plot()

    cv2.imshow("Fire Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()