import cv2 as cv

def rescaleFrame(frame,scale=0.55):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/andamangrp.jpeg")
img1_resized=rescaleFrame(img1,0.5)
cv.imshow("Full body",img1_resized)

grey=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow("Grey",grey)

haar_cascade_body=cv.CascadeClassifier("fullbody_haar.xml")
body_rect=haar_cascade_body.detectMultiScale(grey,scaleFactor=1.1,minNeighbors=2)
print(f"Number of body detected is : {len(body_rect)}")


for (x,y,w,h) in body_rect:
    detected=cv.rectangle(img1_resized,(x,y),(x+w,y+h),(255,0,0),thickness=3)

cv.imshow("Detected",detected)
cv.waitKey(0)