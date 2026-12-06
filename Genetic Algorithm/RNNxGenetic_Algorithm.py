import gymnasium as gym
import torch
import torch.nn as nn
import random
from torch.nn.utils import parameters_to_vector, vector_to_parameters

env = gym.make("LunarLander-v3") #Loading the environment

#Hyperparameters
population_count = 100
n_generations = 300
n_episodes = 10
elite_count = round(0.2 * population_count) #Percentage of the population considered the best or elites
std = 0.2 #Standard deviation
successful = 215 #Stopping condition. As soon as the mean is 215, the best genome is returned and the program exits. It's 15 points over the minimum requirement to be considered successful so that the best genome saved is more reliable
HIDDEN_SIZE = 8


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
        states = controller.init_hidden() #Reset the hidden state at the start of each episode
        done = False
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            with torch.no_grad():
                qvalues, states = controller(state_tensor, states) #Pass the hidden and cell state and the current state
                action = torch.argmax(qvalues).item() #Chooses the action with the highest Q-value(greedy approach)
            state, reward, terminated, truncated, _ = env.step(action) #Advancing using the action
            done = terminated or truncated
            total_reward += reward
    return total_reward / n_episodes #Return reward per episode for this genome

#Generating the next generation
def next_generation(population, scores):
    sorted_indices = torch.argsort(scores, descending=True) #Get the indices of the sorted scores in descending order
    elites = [population[i].clone() for i in sorted_indices[:elite_count]] #Picking the genomes that are the fittest to represent the elitism
    new_population = list(elites) #Keeping the elites for the next generation
    best_population = sorted_indices[: round(0.2 * len(population))] #Truncation selection choosing the top 20%
    while len(new_population) < len(population):
        parent1 = population[best_population[torch.randint(len(best_population), (1,))]] #Asexual reproduction with mutation only
        child = parent1
        child += torch.randn_like(parent1) * std #Add a different noise to each weight from the normal distribution with a standard deviation specified by std
        new_population.append(child) #Add child to the population
    return new_population

if __name__ == "__main__":
    controller = RNN()
    n_params = len(parameters_to_vector(controller.parameters())) #The number of parameters of the network

    #Initial configuration of the weights
    population = [torch.randn(n_params) for i in range(population_count)] #Random values from the standard normal distribution. One element(genome) represents all weights of the neural network

    for generation in range(1, n_generations + 1): #Finding the best genome
        scores = torch.tensor([fitness(controller, genome) for genome in population]) #Reward associated with each genome from the population

        best_score = scores.max().item() #Best average of the current generation
        mean_score = scores.mean().item() #Mean of all averages of the current generation
        print(f"Generation #{generation} with the best reward {best_score} and a mean of {mean_score}.")

        if best_score >= successful:
            temp = n_episodes
            best_genome = population[torch.argmax(scores)]
            n_episodes = 100
            consistent = fitness(controller, best_genome)
            if consistent >= 200: #After an agent scores over the required points across n_episodes, it is also tested for 100 episodes to avoid a lucky agent. If the agent scores 200 points over 100 episodes, it's considered a solution for the Lunar Lander
                vector_to_parameters(best_genome, controller.parameters())  #Using the best genome for the controller
                torch.save(controller.state_dict(), "lunar_lander_params.pt")  #Saving the weights and biases
                print("Weights found successfully!")
                break
            n_episodes = temp
        population = next_generation(population, scores) #Build next generation
    env.close()
