import random
import matplotlib.pyplot as plt
pc=0
wc=0
b=0
lr=0.1
minutes = []
losses = []
for i in range(50):
    payload = random.uniform(0, 2)
    wind = random.uniform(0, 2)
    noise = random.gauss(0, 0.5)
    minutes.append([payload,wind,20-4*payload-1*wind+noise])

print(minutes)

for iteration in range(1000):
    error = 0
    step_p = 0
    step_w = 0
    loss = 0
    for minute in minutes:
        payload = minute[0]
        wind = minute[1]
        ft = minute[2]
        guess = pc * payload + wc*wind + b
        error += guess - ft
        step_p += (guess - ft)*payload
        step_w += (guess - ft)*wind
        loss += (guess - ft)**2
    error = error/len(minutes)
    step_p = step_p/len(minutes)
    step_w = step_w/len(minutes)
    loss = loss/len(minutes)
    losses.append(loss)
    pc = pc-lr*2*step_p
    wc = wc-lr*2*step_w
    b = b-lr*2*error
    print("weight Payload: ", pc)
    print("weight Wind: ", wc)
    print("b: ", b)
    print("Square of error: ", loss)
    print("-------------------")

plt.plot(losses)
plt.show()