import cv2 as cv
import numpy as np


def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/paris.jpg")
img1_resized=rescaleFrame(img1,0.28)
cv.imshow("Paris",img1_resized)

gray=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow('Gray',gray)

# Laplacian
lap=cv.Laplacian(gray,cv.CV_64F)
lap=np.uint8(np.absolute(lap))
cv.imshow("Laplacian",lap)

# Sobel
sobelx=cv.Sobel(gray,cv.CV_64F,1,0)
sobely=cv.Sobel(gray,cv.CV_64F,0,1)
combined_sobel=cv.bitwise_or(sobelx,sobely)

cv.imshow("Sobel X",sobelx)
cv.imshow("Sobel Y",sobely)
cv.imshow("Combined Sobel",combined_sobel)

# Canny
cannygrey=cv.Canny(gray,150,175)
cv.imshow("Canny",cannygrey)

cv.waitKey(0)