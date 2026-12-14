import numpy as np
from numpy.random import randn

N, D_in, H,D_out = 64, 1000, 100, 10
x, y = randn(N, D_in), randn(N, D_out)
w1, w2 = randn(D_in, H), (H, D_out)

# x = (64, 1000)
# y = (64, 10)
# w1 = (1000, 100)
# w2 = (100, 10)

for t in range(2000):
    h = 1/(1+np.exp(-x.dot(w1)))
    y_pred = h.dot(w2)
    loss = np.square(y_pred - y).sum() # loss 계산


    grad_y_pred = 2.0 * (y_pred - y) # grad_y = (64, 10) 
    grad_w2 = h.T.dot(grad_y_pred) # h = (64, 1000) # grad_w2 = (1000, 10)
    grad_h = grad_y_pred.dot(w2.T) # grad_h = (64, 100)
    grad_w1 = x.T.dot(grad_h * h * (1-h)) # w1 = (1000, 100)

    w1 -= 1e-4 * grad_w1
    w2 -= 1e-4 * grad_w2