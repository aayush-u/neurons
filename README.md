# neurons
My journey through machine learning, artificial neurons, training neurons and numpy, all in python.

The very first thing I did was learn numpy. I had already some basic python knowledge, and used https://numpy.org/learn/ for official documentation on the library. The first script I wrote using numpy was utilising arrays and creating an array from just dimensions and item amounts. I just experimented with numpy getting my head around it.

Script 1:
```
  import numpy as np
  a = np.array([[1,3,5],
                 [2,5,8]])
  print(a)
  print(a[1,2])
  b = np.arange(15).reshape(5,3)
  print(b)
  print(b[4,2])
```
I found the dot product enormously useful as it saves the trouble of doing the much more tedious vect1[0] * vect2[0] + ..... every time to find the dot product for vector comparison. I mapped this out by drawing a cartesian plane on paper and working out what exactly my program had to do in order to achieve the desired comparison

<img width="1305" height="996" alt="WIN_20261218_22_39_32_Pro" src="https://github.com/user-attachments/assets/c9cda478-cbc2-471b-b2c0-f8d0a1945703" />

This led to the creation of script 2, to calculate the dot product of 2 different vectors in respect to the first vector. This was the first step in creating an artificial neuron.

Script 2:
```
  import numpy as np
  
  vect1 = [1,1]
  vect2 = [2,1]
  vect3 = [2,0]
  
  firstmult = vect1[0] * vect2[0]
  secmult = vect1[1] * vect2[1]
  dp1 = firstmult + secmult
  
  thirdmult = vect1[0] * vect3[0]
  fourthmult = vect1[1] * vect3[1]
  dp2 = thirdmult + fourthmult
  
  dp3 = np.dot(vect1,vect2)
  
  print(dp1,dp3)
```
