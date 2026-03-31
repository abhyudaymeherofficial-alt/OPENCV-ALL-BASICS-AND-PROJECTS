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

blank=np.zeros(img1_resized.shape[:2],dtype="uint8")

b,g,r=cv.split(img1_resized)

cv.imshow("Blue",b)
cv.imshow("Green",g)
cv.imshow("Red",r)

print(img1.shape)
print(b.shape)
print(g.shape)
print(r.shape)

merged=cv.merge([b,b,r])
cv.imshow("Merged",merged)

blue=cv.merge([b,blank,blank])
green=cv.merge([blank,g,blank])
red=cv.merge([blank,blank,r])

cv.imshow("Blueblank",blue)
cv.imshow("Greenblank",green)
cv.imshow("Redblank",red)

cv.waitKey(0)