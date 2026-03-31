import cv2 as cv


def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/paris.jpg")
img1_resized=rescaleFrame(img1,0.28)
cv.imshow("Paris",img1_resized)

gray=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow("Gray",gray)

# Simple Thresholding
thresholdgray,threshgray=cv.threshold(gray,120,255,cv.THRESH_BINARY)
cv.imshow("Simple Thresholded",threshgray)

thresholdgray_inv,threshgray_inv=cv.threshold(gray,120,255,cv.THRESH_BINARY_INV)
cv.imshow("Simple Thresholded Inverse",threshgray_inv)

# Adaptive Thresholding
adaptive_thresh=cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY,11,5)
cv.imshow("Adaptive Thresholding",adaptive_thresh)

cv.waitKey(0)