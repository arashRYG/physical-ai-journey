x = 4
w = 1
lr=0.0625
target = 6
for i in range(10):
    guess = w*x
    print(i)
    print("Guess: ",guess)
    print("Weight: ",w)
    w = w - lr * 2 * (guess - target) * x
    print("Error: ", guess-target)
    print("----------------")
