import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np


def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/paris.jpg")
img1_resized=rescaleFrame(img1,0.28)
cv.imshow("Paris",img1_resized)

blank=np.zeros(img1_resized.shape[:2],dtype="uint8")

gray=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow("Gray",gray)

circle1=cv.circle(blank,(img1_resized.shape[1]//2,img1_resized.shape[0]//2),100,255,-1)
cv.imshow("Mask",circle1)

mask=cv.bitwise_and(gray,gray,mask=circle1)
cv.imshow("Mask",mask)


#Grayscale histogram
gray_hist=cv.calcHist([gray],[0],mask,[256],[0,256])

plt.figure()
plt.title("Grayscale Histogram")
plt.xlabel("Bins")
plt.ylabel("# of pixels")
plt.plot(gray_hist)
plt.xlim([0,256])
plt.show()


maskcolor=cv.bitwise_and(img1_resized,img1_resized,mask=circle1)
cv.imshow("MASKCOLOR",maskcolor)

# Colour Histogram
colors=('b','g','r')
for i,col in enumerate(colors):
    hist=cv.calcHist([img1_resized],[i],None,[256],[0,256])
    plt.plot(hist,color=col)
    plt.xlim([0,256])

plt.show()

cv.waitKey(0)