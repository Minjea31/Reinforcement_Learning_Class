from dezero import Model
import dezero.functions as F
import dezero.layers as L
import numpy as np

class QNet(Model):
    def __init__(self):
        super().__init__()
        self.l1 = L.Linear(100) # 중간층 크기
        self.l2 = L.Linear(4) # 행동의 크기 (가능한 행동의 갯수)

    def forward(self, x):
        x = F.relu(self.l1(x))
        x = self.l2(x)
        return x

def one_hot(state):
    HEIGHT, WIDTH = 3,4
    vec = np.zeros(HEIGHT * WIDTH, dtype = np.float32)

    # state에 해당하는 원소만 1.0으로 설정
    y,x = state
    idx = WIDTH * y + x
    vec[idx] = 1.0

    # 배치 처리를 위해 새로운 축 추가
    return vec[np.newaxis, : ]


qnet = QNet()

state = (2,0)
state = one_hot(state) # 원-핫 벡터로 변환

qs = qnet(state)
print(state)
print(qs.shape)