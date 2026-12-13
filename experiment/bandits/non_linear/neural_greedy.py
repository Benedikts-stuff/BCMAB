import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from experiment.bandits.non_linear.models.neural import SingleArmNetwork


class NeuralGreedy:
    def __init__(self, n_arms, context_dim, alpha):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.arm_counts = np.zeros(self.n_arms)
        self.gamma = 1e-8

        self.alpha = alpha

        self.models = [SingleArmNetwork(self.context_dim) for _ in range(self.n_arms)]
        self.optimizer = [optim.Adam(model.parameters(), lr=0.01) for model in self.models]
        self.criterion = nn.MSELoss()

        self.models_c = [SingleArmNetwork(self.context_dim) for _ in range(self.n_arms)]
        self.optimizer_c = [optim.Adam(model.parameters(), lr=0.01) for model in self.models_c]
        self.criterion_c = nn.MSELoss()

        self.contexts_seen = [[] for _ in range(self.n_arms)]
        self.rewards_seen =[[] for _ in range(self.n_arms)]
        self.costs_seen = [[] for _ in range(self.n_arms)]

    def select_arm(self, context, t):
        if t< self.n_arms:
            return t

        epsilon = min(1, self.alpha * (self.n_arms / (t + 1)))
        arm: any
        if np.random.rand() < epsilon:
            arm = np.random.randint(self.n_arms)  # Explore
        else:
            context_tensor = torch.DoubleTensor(context).unsqueeze(0)
            context_tensor.requires_grad = True

            reward = np.array([self.models[t](context_tensor).detach().numpy().squeeze(0)  for t in range(self.n_arms)])
            cost = np.array([self.models_c[t](context_tensor).detach().numpy().squeeze(0)  for t in range(self.n_arms)])
            arm = np.argmax(reward / (cost+self.gamma))


        return arm

    def update(self, actual_reward, actual_cost, chosen_arm, context):
        self.arm_counts[chosen_arm] +=1

        self.contexts_seen[chosen_arm].append(context)
        self.rewards_seen[chosen_arm].append(actual_reward)
        self.costs_seen[chosen_arm].append(actual_cost)

        if sum(len(v) for v in self.contexts_seen) < 3000:
            self.update_parameters_reward(chosen_arm, self.contexts_seen[chosen_arm], self.rewards_seen[chosen_arm])

            self.update_parameters_cost(chosen_arm,  self.contexts_seen[chosen_arm], self.costs_seen[chosen_arm])

    def update_parameters_reward(self, action, contexts, rewards):
        scale_factor = 1

        scaled_rewards = [r * scale_factor for r in rewards]

        batch_size = min(len(contexts), 48)

        dataset = TensorDataset(torch.DoubleTensor(contexts), torch.DoubleTensor(scaled_rewards))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model = self.models[action]
        model = model.double()
        optimizer = self.optimizer[action]

        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        model.train()

        for batch, reward in dataloader:
            optimizer.zero_grad()

            predicted_reward = model(batch).squeeze()

            loss = self.criterion(predicted_reward, reward)

            loss.backward()
            optimizer.step()

        scheduler.step()

    def update_parameters_cost(self, action, contexts, costs):
        scale_factor = 1

        scaled_costs = [r * scale_factor for r in costs]

        batch_size = min(len(contexts), 48)

        dataset = TensorDataset(torch.DoubleTensor(contexts), torch.DoubleTensor(scaled_costs))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        model = self.models_c[action]
        model = model.double()
        optimizer = self.optimizer_c[action]

        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        model.train()

        for batch, cost in dataloader:
            optimizer.zero_grad()

            predicted_cost = model(batch).squeeze()

            loss = self.criterion(predicted_cost, cost)

            loss.backward()

            optimizer.step()


        scheduler.step()


