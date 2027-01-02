x=3
w1=2
w2=5
target=28
error = 0
def get_losses(w1,w2):
    error = x*w1*w2 -target
    return error*error

print(get_losses(w1,w2))