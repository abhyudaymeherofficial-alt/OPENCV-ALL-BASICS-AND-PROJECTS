import cv2 as cv

def rescaleFrame(frame,scale=0.55):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/andamangrp.jpeg")
img1_resized=rescaleFrame(img1,0.5)
cv.imshow("Face",img1_resized)

gray=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow("Gray",gray)

haar_cascade_face=cv.CascadeClassifier("video_face_classifier/haar_face.xml")
face_rect=haar_cascade_face.detectMultiScale(gray,scaleFactor=1.3,minNeighbors=3)

print(f'Number of faces found: {len(face_rect)}')

for (x,y,w,h) in face_rect:
    detected=cv.rectangle(img1_resized,(x,y),(x+w,y+h),(0,255,0),thickness=2)

cv.imshow("Detected",detected)
cv.waitKey(0)