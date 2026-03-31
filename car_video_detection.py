import cv2 as cv

def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)

    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

capture=cv.VideoCapture("D:/pythontrail1/images/3586006-hd_1280_720_30fps.mp4")

def max(a,b):
    if b<a:
        return a
    elif b>a:
        return b
    else:
        return b
maximum=0
while True:
    isTrue,frame=capture.read()
    if not isTrue:
        break
    frame_resized=rescaleFrame(frame,0.4)
    grey=cv.cvtColor(frame_resized,cv.COLOR_BGR2GRAY)
    cv.imshow("Video resized",frame_resized)
    cv.imshow("Video gray",grey)
    haarcascade_classifier_car=cv.CascadeClassifier("cars_haar.xml")
    rectface=haarcascade_classifier_car.detectMultiScale(grey,scaleFactor=1.1,minNeighbors=2)
    print(f"Number of cars {len(rectface)}")
    maximum=max(len(rectface),maximum)


    for (x,y,w,h) in rectface:
        detected=cv.rectangle(frame_resized,(x,y),(x+w,y+h),(255,0,0),thickness=2)
        cv.putText(detected, "Car detected", (x, y), cv.FONT_ITALIC, 0.5, (0, 255, 0), 2)
        cv.imshow("Detected", detected)

    if cv.waitKey(20) & 0xFF == ord('d'):
        break

print(f"Max Number of cars is: {maximum}")
capture.release()
cv.destroyAllWindows()