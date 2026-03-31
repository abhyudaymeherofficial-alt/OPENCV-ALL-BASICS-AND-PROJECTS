import cv2 as cv
import numpy as np

blank=np.zeros((400,400),dtype="uint8")

rectangle1=cv.rectangle(blank.copy(),(30,30),(370,370),255,-1)
circle1=cv.circle(blank.copy(),(200,200),200,255,-1)

cv.imshow("Rectangle",rectangle1)
cv.imshow("Circle",circle1)

# bitwise AND --> intersecting regions
bitwiseand=cv.bitwise_and(rectangle1,circle1)
cv.imshow("BITWISE AND",bitwiseand)

# bitwise OR --> non-intersecting and intersecting regions
bitwiseor=cv.bitwise_or(rectangle1,circle1)
cv.imshow("BITWISE OR",bitwiseor)

# bitwise XOR --> non-intersecting regions
bitwisexor=cv.bitwise_xor(rectangle1,circle1)
cv.imshow("BITWISE XOR",bitwisexor)

# bitwise NOT
bitwisenot=cv.bitwise_not(rectangle1)
cv.imshow("BITWISE NOT",bitwisenot)



cv.waitKey(0)