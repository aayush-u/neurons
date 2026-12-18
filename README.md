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



<img width="418" alt="Cartesian Plane Working" src="https://github.com/user-attachments/assets/a9c7e67d-e9a7-4ecb-9945-0336620cad95" />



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
After experimenting for a while with dot product multiplication, I stumbled across an article which turned out to be my first real dive into the world of machine learning and training, culminating in a 1 parameter model. This article (https://www.digitalocean.com/community/tutorials/sigmoid-activation-function-python#relu-activation-function) explained how sigmoid functions could be programmed, using numpy, and implemented into a neuron to make the output a cleaner prediction then an incomparable fraction. The fuction:

<img width="303" height="105" alt="image" src="https://github.com/user-attachments/assets/24e966a3-689c-4590-a106-a32ee3ad417e" />

can be represented in python as:
```
  def sigmoid(x):
      return 1 / (1 + np.exp(-x))
```
Annd using this function, I was able to create script 3 which defined 2 vectors, one of which an "input" vector and the other a "weight, and created a prediction as to what the outcome of the first vector, combined with the weights, will result in. When I was learning this, I found it a hard time to visualise this as a real world example, so I will try my best to give one here now.

Take the first vector as [2.74, 1.88]. Without additional data, e.g. a dataset, the neuron has no idea what its calculating, so lets attach some data. Lets take 2.74 hours spent studying for a Maths Mock, and 1.88 hours spent doomscrolling.

And the "weight" or second vector being [0.33, -0.9] would basically mean that studying helps a little (+0.33) but doomscrolling hurts a lot (-0.9).

Now the prediction is more difficult, as it is solely what you define it to be. Here we can define it as the chance I will pass the test. The prediction given by the code below would be 0.312.... which is roughly 31.3%. This means I have a 31.3% chance of passing the mock.

I did indeed pass the mock, I actually managed to get a 9 too, but whats more relevant is the code.

Script 3
```
  import numpy as np
  v1 = [2.74 , 1.88]
  v2 = [0.33 , -0.9]
  
  def sigmoid(x):
      return 1 / (1 + np.exp(-x)) #
  
  def prediction(v1 , v2 ,):
      l1 = np.dot(v1 , v2)
      l2 = sigmoid(l1)
      return l2
  
  finalp = prediction(v1 , v2)
  
  print(f"The prediction was {finalp}")
```
