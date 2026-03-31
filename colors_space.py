import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np


def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/paris.jpg")
img1_resized=rescaleFrame(img1,0.23)
cv.imshow("Paris",img1_resized)

# BGR to Grayscale
gray=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow("Gray",gray)

#BGR TO HSV
hsv=cv.cvtColor(img1_resized,cv.COLOR_BGR2HSV)
cv.imshow("HSV",hsv)

#BGR to L*a*b
lab=cv.cvtColor(img1_resized,cv.COLOR_BGR2LAB)
cv.imshow("LAB",lab)

#BGR TO RGB
rgb=cv.cvtColor(img1_resized,cv.COLOR_BGR2RGB)
cv.imshow("RGB",rgb)

#HSV TO BGR
hsv_bgr=cv.cvtColor(hsv,cv.COLOR_HSV2BGR)
cv.imshow("HSV ---> BGR",hsv_bgr)

cv.waitKey(0)