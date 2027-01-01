import random
import matplotlib.pyplot as plt
w=0
b=0
lr=0.1
points = []
losses = []
xs = []
ys = []
for i in range(50):
    x = random.uniform(0,2)
    y = 3*x+2+random.gauss(0, 0.5)
    points.append([x, y])
    xs.append(x)
    ys.append(y)

for a in range(1000):
    error = 0
    step = 0
    loss = 0
    for i in range(len(points)):
        guess = w*points[i][0] + b
        error = error + guess - points[i][1]
        step = step + (guess - points[i][1]) * points[i][0]
        loss = loss + (guess - points[i][1]) ** 2
    error = error/len(points)
    step = step/len(points)
    loss = loss/len(points)
    losses.append(loss)
    w = w-lr*2*step
    b = b-lr*2*error
    print("weight: ",w)
    print("b: ",b)
    print("Square of error: ",loss)
    print("-------------------")

#plt.plot(losses[:50])
#plt.show()

plt.scatter(xs, ys)
plt.plot([0, 2], [b, w*2+b])
plt.show()