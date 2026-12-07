import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import random

from matplotlib import pyplot as plt
from torch.nn.utils import parameters_to_vector, vector_to_parameters

#Hyperparameters
population_count = 50
n_generations = 300
n_episodes = 20
elite_count = 2 #round(0.03 * population_count) #Percentage of the population considered the best or elites
mutation_rate = 1.0 #The chance every parameter have to mutate
mutation_sigma = 0.05 #The maximum strength of the mutation.
crossover_rate = 0.0 #Probability of genome mixing of two parents in child
success_threshold = 200 #As stated in the Gymnasium environment, rewards >= 200 are considered as solutions
HIDDEN_SIZE = 16


INPUT_SIZE = 8 #Number of states
OUTPUT_SIZE = 4 #Number of actions
#Small recurrent network
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = HIDDEN_SIZE
        self.lstm = nn.LSTMCell(INPUT_SIZE, self.hidden_size) #Long short-term memory mechanism
        self.layer = nn.Linear(self.hidden_size, OUTPUT_SIZE)

    def forward(self, x, states):
        hidden_state, cell_state = self.lstm(x, states)
        output = self.layer(hidden_state)
        return output, (hidden_state, cell_state)

    def init_hidden(self): #Hidden layer initializaton
        return (torch.zeros(self.hidden_size), torch.zeros(self.hidden_size)) #Hidden and cell state

#Evaluating a genome over multiple episodes
def fitness(controller, genome):
    vector_to_parameters(genome, controller.parameters()) #Replace the current weights of the network with the genome's values
    total_reward = 0
    for episode in range(n_episodes): #Run episodes with the weights of the current genome
        state, _ = env.reset()
        hidden_state = controller.init_hidden() #Reset the hidden state at the start of each episode
        done = False
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            with torch.no_grad():
                action_scores, hidden_state = controller(state_tensor, hidden_state) #Pass the hidden and cell state and the current state
                action = torch.argmax(action_scores).item() #Chooses the action with the highest Q-value(greedy approach)
            state, reward, terminated, truncated, _ = env.step(action) #Advancing using the action
            done = terminated or truncated
            total_reward += reward
    return total_reward / n_episodes #Return reward per episode for this genome

#Generating the next generation
def next_generation(population, scores):
    sorted_indices = torch.argsort(scores, descending=True) #Get the indices of the sorted scores in descending order
    elites = [population[i].clone() for i in sorted_indices[:elite_count]] #Picking the genomes that are the fittest to represent the elitism
    new_population = list(elites) #Keeping the elites for the next generation
    best_population = sorted_indices[: round(0.25 * len(population))] #Truncation selection choosing the top 25%
    while len(new_population) < len(population):
        parent1 = population[best_population[torch.randint(len(best_population), (1,))]]
        parent2 = population[best_population[torch.randint(len(best_population), (1,))]]

        if torch.rand(1).item() < crossover_rate:
            #Uniform crossover
            child = torch.where(torch.rand_like(parent1) < 0.5, parent1, parent2) #Each weight has a 50% to come from either parent1 or parent2. Whenever condition is True, an element from parent1 is picked and from parent2 otherwise

        else:
            child = parent1.clone()

        # Mutation happens regardless of crossover
        mutating_parameters = torch.rand_like(child) < mutation_rate #Every parameter has a 100% chance to be selected
        mutation_strength = torch.randn_like(child) * mutation_sigma #Selected parameters receive noise added to their weight within .05 standard dev.
        child = child + mutating_parameters * mutation_strength #Applies selected parameters and noise to the child
        new_population.append(child) #Add child to the population
    return new_population

def generate_fitness_trajectory_plot(best_rewards, mean_rewards, best_baseline_rewards):
    generations = np.arange(len(best_rewards))

    plt.figure(figsize = (8,8))
    plt.title("RNN Evolutionary Fitness Trajectory")
    plt.plot(generations, best_rewards, label = "Best Fitness", color="orange", alpha = 0.8)
    plt.plot(generations, mean_rewards, label = "Mean Fitness", color="blue")
    plt.axhline(y = best_baseline_reward, label = "Best Initial Configuration", color = "black", linestyle = "--", alpha = 0.5)
    plt.axhline(y = success_threshold, label ="Success Threshold", color ="green", linestyle ="--", alpha = 0.5)
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("RNN_Fitness_Figure.png")
    plt.show()


if __name__ == "__main__":
    env = gym.make("LunarLander-v3") #Loading the environment
    controller = RNN()
    n_params = len(parameters_to_vector(controller.parameters())) #The number of parameters of the network

    # Initial configuration of the weights
    population = [parameters_to_vector(RNN().parameters()).detach().clone() for _ in range(population_count)]

    #Used for figure generation
    best_rewards = []
    best_baseline_reward = 0.0
    mean_rewards = []

    """
    population = [
        torch.randn(n_params) for i in range(
        population_count)
    ]  # Random values from the standard normal distribution. One element(genome) represents all weights of the neural network
    """
    best_fitness = success_threshold
    for generation in range(1, n_generations + 1): #Finding the best genome
        scores = torch.tensor([fitness(controller, genome) for genome in population]) #Reward associated with each genome from the population

        # Select the IC with the highest score/reward and save it as baseline
        if generation == 1:
            baseline_genome = population[torch.argmax(scores)]
            best_baseline_reward = scores.max().item()
            vector_to_parameters(baseline_genome, controller.parameters())
            torch.save(controller.state_dict(), "baseline_params.pt")
        best_score = scores.max().item() #Best average of the current generation
        mean_score = scores.mean().item() #Mean of all averages of the current generation
        print(f"Generation #{generation} with the best reward {best_score} and a mean of {mean_score}.")

        best_rewards.append(best_score)
        mean_rewards.append(mean_score)

        if best_score >= success_threshold:
            temp = n_episodes
            best_genome = population[torch.argmax(scores)]
            n_episodes = 100
            consistent = fitness(controller, best_genome)
            if consistent >= 200: #After an agent scores over the required points across n_episodes, it is also tested for 100 episodes to avoid a lucky agent. If the agent scores 200 points over 100 episodes, it's considered a solution for the Lunar Lander
                vector_to_parameters(best_genome, controller.parameters()) #Using the best genome for the controller
                torch.save(controller.state_dict(), "lunar_lander_params.pt") #Saving the weights and biases
                print("Weights found successfully!")
                break #Program ends once the best agent is found
        population = next_generation(population, scores) #Build next generation
    env.close()
    generate_fitness_trajectory_plot(best_rewards, mean_rewards, best_baseline_reward)

    # Save results
    np.savez("RNN_Results.npz",
             best_rewards=best_rewards,
             mean_rewards=mean_rewards,
             best_baseline_reward=best_baseline_reward,
    )