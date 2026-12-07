import numpy as np
from dezero import Model
import dezero.layers as L
import dezero.functions as F

# 데이터 셋 생성
np.random.seed(0)
x = np.random.randn(100, 1)
y = np.sin(2 * np.pi * x) + np.random.randn(100, 1)

lr = 0.2
iters = 10000

class TwoLayerNet(Model): # 2층 신경망
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.l1 = L.Linear(hidden_size)
        # DeZero의 L.Linear()는 내부적으로 가중치 W를 랜덤하게 초기화하고, 편향 b는 0으로 초기화
        # Linear 함수는 y = xW + b 행렬을 계산함.
        # y = x.dot(W) + b 내부적으로 이렇게 계산함.
        # 가중치에 접근하고 싶으면 self.l1.W.data로 접근하면 됌.
        self.l2 = L.Linear(out_size)

    def forward(self, x):
        y = F.sigmoid(self.l1(x))
        y = self.l2(y)
        return y

model = TwoLayerNet(10,1) # 신경망 모델 생성

for i in range(iters):
    y_pred = model.forward(x)
    loss = F.mean_squared_error(y, y_pred)

    model.cleargrads()
    loss.backward()

    for p in model.params():
        p.data -= lr * p.grad.data

    if i % 1000 == 0:
        print(loss)

print(model.l1.W.data)

    