import torch
import torch.nn as nn
import numpy as np
import random
import torch.optim as optim
import gymnasium as gym
from collections import deque
from collections import namedtuple
import matplotlib.pyplot as plt

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

class DQN:
    def __init__(self, env, discount_factor=0.99, epsilon_greedy=1.0, epsilon_min=0.05, epsilon_decay=0.99, learning_rate=0.001, max_memory_size=100000):
        self.env = env #Gymnasium environment, lunar lander in this case
        self.state_size = env.observation_space.shape[0]
        self.action_size = env.action_space.n
        self.memory = deque(maxlen=max_memory_size) #Replay buffer mechanism for dqn
        self.gamma = discount_factor #0.99 meaning that the agent is far-sighted
        self.epsilon = epsilon_greedy #Starting out with 1 and decaying down to 0.05
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.lr = learning_rate

        #Policy Network
        self.model = nn.Sequential(nn.Linear(self.state_size, 200), nn.ReLU(), nn.Linear(200, 100), nn.ReLU(), nn.Linear(100, self.action_size))

        #Target Network
        self.model_clone = nn.Sequential(nn.Linear(self.state_size, 200), nn.ReLU(), nn.Linear(200, 100), nn.ReLU(), nn.Linear(100, self.action_size))

        #Initialize target network with the same weights
        self.update_target_network()

        self.loss_fn = nn.MSELoss() #Mean Squared Error as the loss function
        self.optimizer = optim.Adam(self.model.parameters(), self.lr) #Using Adam as optimizer

    def update_target_network(self):
        #Copies weights from the policy network to the target network.
        self.model_clone.load_state_dict(self.model.state_dict())

    def store(self, transition):
        #Store the experience in replay buffer
        self.memory.append(transition)

    def choose_action(self, state):
        if np.random.rand() <= self.epsilon: #Choosing an action based on randomness
            return np.random.choice(self.action_size)
        with torch.no_grad(): #Choosing an action based on a greedy approach, selecting the action with the greatest Q-value
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0) #From dimension (4,) to (1,4)
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()

    def train(self, batch_samples):
        states, actions, rewards, next_states, dones = zip(*batch_samples)

        states_batch = torch.FloatTensor(np.array(states))
        actions_batch = torch.LongTensor(actions).unsqueeze(1) #Unsqueeze adds a new dimension to the tensor. It's necessary for the subsequent calculations
        next_states_batch = torch.FloatTensor(np.array(next_states))
        rewards_batch = torch.FloatTensor(rewards).unsqueeze(1)
        done_batch = torch.FloatTensor(dones).unsqueeze(1)

        pred = self.model(states_batch).gather(1, actions_batch) #Calculating the predicted Q-values for the states in the batch sample. It takes only the predicted Q-values for the actions taken in the past
        target = 0
        with torch.no_grad(): #Not tracking the gradients for the target network(model_clone)
            max_Q_value_next_state = self.model_clone(next_states_batch).max(dim=1, keepdim=True)[0] #Part of the Bellman equation. Returns the best future Q-value
            target = rewards_batch + self.gamma * max_Q_value_next_state * (1 - done_batch) #Bellman equation. It calculates the target Q-values for the current batch

        loss = self.loss_fn(pred, target) #Calculating current loss
        self.optimizer.zero_grad() #Clear gradients from the previous step
        loss.backward() #Backprop
        self.optimizer.step() #Update the weights

def plot_learning(rewards):
    episodes = np.arange(len(rewards)) + 1
    plt.xlabel('Episodes')
    plt.ylabel('Total rewards')
    plt.xlim([0, len(episodes)])
    plt.ylim([-300, 400])
    plt.plot(episodes, rewards, marker='o')
    plt.show()

n_episodes = 1000
batch_size = 32
init_memory_size = 100000 #Initial buffer memory
sync = 50 #Update the target network every 50th action in an episode

if __name__ == '__main__':
    env = gym.make('LunarLander-v3')
    agent = DQN(env)
    state, _ = env.reset()

    #Filling up the replay memory by storing experiences after undertaking an action. Necessary before starting the learning process
    for i in range(init_memory_size):
        action = agent.choose_action(state)
        next_state, reward, done, truncated, _ = env.step(action) #Changing the environment based on the chosen action
        finished = done or truncated #Truncated if more than 1000 steps are taken in one episode and done if the model crashes or lands successfully
        agent.store(Transition(state, action, reward, next_state, finished)) #Store current transition in replay buffer
        if finished: #If episode ends, reset the environment
            state, _ = env.reset()
        else:
            state = next_state

    count = 0
    total_rewards = []
    for episode in range(n_episodes):
        state, _ = env.reset()
        score = 0 #Total reward for one episode
        finished = False
        while not finished:
            count += 1
            #Making an action
            action = agent.choose_action(state)
            next_state, reward, done, truncated, _ = env.step(action) #Changing the environment based on the chosen action
            finished = done or truncated #Truncated if more than 1000 steps are taken in one episode and done if the model crashes or lands successfully
            agent.store(Transition(state, action, reward, next_state, finished)) #Store experience in replay buffer
            state = next_state
            score += reward

            #Training
            samples = random.sample(agent.memory, batch_size) #Choose a random batch of past experiences
            agent.train(samples) #Update weights using the batch of past experiences

            #Sync target network weights
            if count % sync == 0:
               agent.update_target_network()

            #Episode finished
            if finished:
                total_rewards.append(score)
                print(f'Episode: {episode}/{n_episodes}, Total reward: {score}, Epsilon: {agent.epsilon:.3f}')
                break
        #Decay epsilon by epsilon_decay meaning that it becomes less random and more greedy when choosing actions
        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay

    plot_learning(total_rewards) #Plot the result