import cv2 as cv

def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)

    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

capture=cv.VideoCapture(0)
while True:
    isTrue,frame=capture.read()
    frame_resized=rescaleFrame(frame,0.73789)
    grey = cv.cvtColor(frame_resized, cv.COLOR_BGR2GRAY)
    cv.imshow("Video resized",frame_resized)
    cv.imshow("Video resized grey", grey)
    haarcascade_face_classifier=cv.CascadeClassifier("video_face_classifier/haar_face.xml")
    face_rect=haarcascade_face_classifier.detectMultiScale(grey,scaleFactor=1.1,minNeighbors=2)
    print(f"No of face found: {len(face_rect)}")

    for(x,y,w,h) in face_rect:
        detected=cv.rectangle(frame_resized,(x,y),(x+w,y+h),(0,255,0),thickness=2)
        cv.putText(detected,"Face detected",(x,y),cv.FONT_ITALIC,0.5,(0,255,0),2)
    cv.imshow("Detected",detected)

    if cv.waitKey(20) & 0xFF==ord('d'):
        break



capture.release()
cv.destroyAllWindows()