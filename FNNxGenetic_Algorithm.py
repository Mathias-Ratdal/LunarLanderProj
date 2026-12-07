import gymnasium as gym
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

torch.manual_seed(42)
env = gym.make("LunarLander-v3") #Loading the environment

#Hyperparameters
population_count = 100
n_generations = 200
n_episodes = 10
elite_count = round(0.05 * population_count) #Proportion of the population considered the best or elites
mutation_rate = 0.2
crossover_rate = 0.8
std = 0.3 #Standard deviation
successful = 215 #Stopping condition. As soon as the best reward is 215 (15 more than the minimum requirement to be considered successful), the best genome is checked by testing it in a 100 episodes sequence. The addition of 15 is arbitrary and is meant to make it more reliable instead of returning the first network that gets 200 on average
HIDDEN_SIZE = 32

INPUT_SIZE = 8 #Number of states
OUTPUT_SIZE = 4 #Number of actions

#Small feedforward neural network
class NN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(INPUT_SIZE, HIDDEN_SIZE), nn.Tanh(), nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE))

    def forward(self, x):
        return self.net(x)

#Evaluating a genome over multiple episodes
def fitness(controller, genome):
    vector_to_parameters(genome, controller.parameters()) #Replace the current weights of the network with the genome's values
    total_reward = 0
    for episode in range(n_episodes): #Run episodes with the weights of the current genome
        state, _ = env.reset()
        done = False
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            action = None
            with torch.no_grad():
              action = torch.argmax(controller(state_tensor)).item() #Chooses the action with the highest Q-value(greedy approach)
            state, reward, terminated, truncated, _ = env.step(action) #Advancing using the action
            done = terminated or truncated
            total_reward += reward
    return total_reward / n_episodes #Return reward per episode/average reward for this genome

#Generating the next generation
def next_generation(population, scores):
    sorted_indices = torch.argsort(scores, descending=True) #Get the indices of the sorted scores in descending order
    elites = [population[i].clone() for i in sorted_indices[:elite_count]] #Picking the genomes that are the fittest to represent the elitism
    new_population = list(elites)  # Keeping the elites for the next generation
    best_population = sorted_indices[: round(0.25 * len(population))] #Truncation selection choosing the top 25%
    while len(new_population) < len(population):
        parent1 = population[best_population[torch.randint(len(best_population), (1,))]]
        parent2 = population[best_population[torch.randint(len(best_population), (1,))]]
        if torch.rand(1) < crossover_rate and (parent1 != parent2).any(): #There is an 80% chance that the crossover is applied between the 2 chosen parents. The parents also have to be different and avoid the case where parent1 and parent2 are the same genome if the above function happens to choose like this (This piece of code needs improvement)
            # Uniform crossover
            child = torch.where(torch.rand_like(parent1) < 0.5, parent1, parent2) #Each weight has a 50% to come from either parent1 or parent2. Whenever condition is True, an element from parent1 is picked and from parent2 otherwise

            # Mutation
            if torch.rand(1) < mutation_rate:
                child += torch.randn_like(child) * std #Generate new weights where each weight is a random number from the normal distribution with a set std deviation and use that to mutate each weight of the network
            new_population.append(child) #Add child to the population
        else:
            pass
    return new_population

if __name__ == "__main__":
    controller = NN()
    n_params = len(parameters_to_vector(controller.parameters())) #The number of parameters of the network

    #Initial configuration of the weights
    population = [torch.randn(n_params) * std for i in range(population_count)] #Random values from the standard normal distribution. One element(genome) represents all weights of the neural network

    for generation in range(1, n_generations + 1): #Finding the best genome
        scores = torch.tensor([fitness(controller, genome) for genome in population]) #Reward associated with each genome from the population

        best_score = scores.max().item()
        mean_score = scores.mean().item()
        print(f"Generation #{generation} with the best average reward of {best_score} and a mean of {mean_score}.")

        if best_score >= successful:
            temp = n_episodes
            best_genome = population[torch.argmax(scores)]
            n_episodes = 100
            consistent = fitness(controller, best_genome)
            if consistent >= 200: #After an agent scores over the required points across n_episodes, it is also tested for 100 episodes to avoid a lucky agent. If the agent scores 200 points over 100 episodes, it's considered a solution for the Lunar Lander
                vector_to_parameters(best_genome, controller.parameters()) #Using the best genome for the controller
                torch.save(controller.state_dict(), "lunar_lander_params.pt") #Saving the weights and biases
                print("Weights found successfully!")
                break
            n_episodes = temp
        population = next_generation(population, scores) #Build next generation
    env.close()