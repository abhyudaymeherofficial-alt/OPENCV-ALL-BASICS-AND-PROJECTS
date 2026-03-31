import cv2 as cv
import numpy as np


def rescaleFrame(frame,scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)

img1=cv.imread("D:/pythontrail1/images/cat3.jpg")
img1_resized=rescaleFrame(img1,0.5)
cv.imshow("Cat",img1_resized)

gray=cv.cvtColor(img1_resized,cv.COLOR_BGR2GRAY)
cv.imshow("Gray",gray)

blur=cv.GaussianBlur(img1_resized,(5,5),cv.BORDER_DEFAULT)
cv.imshow("Blur",blur)

canny=cv.Canny(img1_resized,125,175)
cv.imshow("Canny edges",canny)

cannyblur=cv.Canny(blur,125,175)
cv.imshow("Cannyblur",cannyblur)

'''
2️⃣ What the contours Variable Stores ?

contours is a list of contour points.
Each contour is stored as a NumPy array of coordinates representing 
the boundary.

Example structure:

contours = [
   [[x1,y1],[x2,y2],[x3,y3]...],   # contour 1
   [[x1,y1],[x2,y2],[x3,y3]...],   # contour 2
   [[x1,y1],[x2,y2],[x3,y3]...]    # contour 3
]

Each point is a pixel coordinate of the edge.

Example:

[[120,50],
 [121,50],
 [122,50],
 [123,51]]

These points together form the outline of the object.

4️⃣ What the hierarchies Variable Stores ?

hierarchies stores the relationship between contours.

Some contours may be:

inside other contours
children of another contour

Example:

Imagine a donut shape:

Outer circle  → parent contour
Inner hole    → child contour

Hierarchy tells OpenCV this relationship.
Structure of hierarchy array:

[Next, Previous, First_Child, Parent]

Example:

[[ 1, -1, -1, -1 ]]

5️⃣ Retrieval Mode You Used

You used:

cv.RETR_LIST

Meaning:

retrieve all contours
ignore hierarchy relationships

Other modes:

Mode	            Meaning
RETR_LIST	        all contours, no hierarchy
RETR_EXTERNAL	    only outer contours
RETR_TREE	        full hierarchy tree
RETR_CCOMP	        two-level hierarchy

6️⃣ Contour Approximation Mode

You used:

cv.CHAIN_APPROX_SIMPLE

This compresses contour points.

Example:

Without compression:

100 points for a straight line

With CHAIN_APPROX_SIMPLE:

only 2 points

This saves memory and speeds processing.
'''

contours,hierarchies=cv.findContours(canny,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
print(f'{len(contours)} contour found')

contoursblur,hierarchiesblur=cv.findContours(cannyblur,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
print(f'{len(contoursblur)} contourblur found')

ret,thresh=cv.threshold(gray,125,225,cv.THRESH_BINARY)
cv.imshow("Thresh",thresh)

blank=np.zeros(img1_resized.shape,dtype="uint8")
cv.imshow("Blank",blank)

cv.drawContours(blank,contoursblur,-1,(0,0,255),1)
cv.imshow("Contour Drawn",blank)

cv.waitKey(0)