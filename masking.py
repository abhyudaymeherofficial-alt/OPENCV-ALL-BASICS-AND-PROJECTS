from curses.textpad import rectangle

import cv2 as cv
import numpy as np

def rescaleFrame(frame,scale=0.95):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/Cute-Cat-Wallpaper-HD.jpg")
img1_resized=rescaleFrame(img1,0.5)
cv.imshow("Cats",img1_resized)

blank=np.zeros(img1_resized.shape[:2],dtype="uint8")
cv.imshow("Blank Image",blank)

mask1=cv.circle(blank,(img1_resized.shape[1]//2,img1_resized.shape[0]//3),120,255,-1)
cv.imshow("Mask",mask1)


masked=cv.bitwise_and(img1_resized,img1_resized,mask=mask1)
cv.imshow("Masked Image",masked)

rectangle1=cv.rectangle(blank.copy(),(30,30),(370,370),255,-1)

cv.waitKey(0)