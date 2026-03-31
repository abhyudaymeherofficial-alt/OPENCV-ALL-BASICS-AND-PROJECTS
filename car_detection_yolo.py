import cv2 as cv
from ultralytics import YOLO

def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)

    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

# Load the pretrained YOLO model
# "yolov8n.pt" is the nano (small and fast) version of the YOLOv8 model
model = YOLO("yolov8n.pt")

# Open the video file using OpenCV
capture = cv.VideoCapture("D:/pythontrail1/images/3586006-hd_1280_720_30fps.mp4")

while True:

    isTrue, frame = capture.read()
    resized_frame=rescaleFrame(frame,0.3)
    # If no frame is returned (video ended), exit the loop
    if not isTrue:
        break
    # Pass the frame into the YOLO model for object detection
    results = model(resized_frame)
    for r in results:

        # Extract bounding box information from results
        boxes = r.boxes
        # Loop through each detected object box
        for box in boxes:

            # Get the detected object's class ID
            # YOLO stores class as a tensor so we convert to integer
            cls = int(box.cls[0])


            # In the COCO dataset, class ID 2 represents "car"
            # So we only process detections that are cars
            if cls == 2:

                # Get the bounding box coordinates
                # xyxy format means:
                # x1,y1 = top-left corner
                # x2,y2 = bottom-right corner
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw a rectangle around the detected car
                cv.rectangle(resized_frame,(x1, y1),(x2, y2),(0, 255, 0),2)
                cv.putText(resized_frame,"Car",(x1, y1),cv.FONT_HERSHEY_SIMPLEX,0.6,(0, 255, 0),2)

            if cls == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw a rectangle around the detected person
                cv.rectangle(resized_frame,(x1, y1),(x2, y2),(255,0,0),2)
                cv.putText(resized_frame,"Person",(x1, y1),cv.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)

            if cls == 1:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw a rectangle around the detected person
                cv.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 0,255), 2)
                cv.putText(resized_frame, "Bicycle", (x1, y1), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0,255), 2)

            if cls == 5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw a rectangle around the detected person
                cv.rectangle(resized_frame, (x1, y1), (x2, y2), (255, 192, 203), 2)
                cv.putText(resized_frame, "Bus", (x1, y1), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 192, 203), 2)

            if cls == 3:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw a rectangle around the detected person
                cv.rectangle(resized_frame, (x1, y1), (x2, y2), (205, 192, 255), 2)
                cv.putText(resized_frame, "Motorcycle", (x1, y1), cv.FONT_HERSHEY_SIMPLEX, 0.6, (205, 192, 255), 2)

            if cls == 7:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # Draw a rectangle around the detected person
                cv.rectangle(resized_frame, (x1, y1), (x2, y2), (205, 192, 255), 2)
                cv.putText(resized_frame, "Truck", (x1, y1), cv.FONT_HERSHEY_SIMPLEX, 0.6, (205, 1, 255), 2)



    cv.imshow("YOLO Car Detection", resized_frame)
    if cv.waitKey(10) & 0xFF == ord('d'):
        break


capture.release()
cv.destroyAllWindows()