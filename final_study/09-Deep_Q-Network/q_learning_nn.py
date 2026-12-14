import numpy as np
from dezero import Variable
import dezero.functions as F
from dezero import Model
import dezero.layers as L
from dezero import optimizers
from common.GridWorld import GridWorld

def one_hot(state):
    HEIGHT, WIDTH = 3, 4
    vec = np.zeros(HEIGHT * WIDTH, dtype=np.float32)
    y,x = state
    idx = WIDTH * y + x
    vec[idx] = 1.0
    return vec[np.newaxis, : ]

class QNet(Model):
    def __init__(self):
        super().__init__()
        self.l1 = L.Linear(100)
        self.l2 = L.Linear(4)

    def forward(self, x):
        y = F.relu(self.l1(x))
        y = self.l2(y)
        return y


class QLearningAgent:
    def __init__(self):
        self.gamma = 0.9
        self.lr = 0.01
        self.epsilon = 0.1
        self.action_size = 4

        self.qnet = QNet()
        self.optimizer = optimizers.SGD(self.lr)
        self.optimizer.setup(self.qnet)

    def get_action(self, state_vec):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_size)
        else:
            qs = self.qnet(state_vec)
            return qs.data.argmax

    def update(self, state, action, reward, next_state, done):
        if done:
            next_q = np.zeros(1)

        else:
            next_qs = self.qnet(next_state)
            next_q = next_qs.max(axis = 1)
            next_q.unchain()

        target = self.gamma * next_q + reward
        qs = self.qnet(state)
        q = qs[:, action]

        loss = F.mean_squared_error(target, q)

        self.qnet.cleargrads()
        loss.backward()
        self.optimizer.update()

        return loss.data