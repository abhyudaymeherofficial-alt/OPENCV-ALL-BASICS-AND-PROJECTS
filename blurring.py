from random import gauss
from statistics import median

import cv2 as cv
import numpy as np


def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/paris.jpg")
img1_resized=rescaleFrame(img1,0.23)
cv.imshow("Paris",img1_resized)

# Averaging
average1=cv.blur(img1_resized,(3,3))
cv.imshow("Average Blur",average1)

# Gaussian Blur
gauss=cv.GaussianBlur(img1_resized,(3,3),0)
cv.imshow("Gaussian Blur",gauss)

# Median Blur
median=cv.medianBlur(img1_resized,3)
cv.imshow("Median Blur",median)

# Bilateral
bilateral=cv.bilateralFilter(img1_resized,10,35,25)
cv.imshow("Bilateral",bilateral)



cv.waitKey(0)