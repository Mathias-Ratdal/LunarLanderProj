import gymnasium as gym
import torch
import torch.nn as nn
import random
from torch.nn.utils import parameters_to_vector, vector_to_parameters

env = gym.make("LunarLander-v3") #Loading the environment

#Hyperparameters
population_count = 50
n_generations = 300
n_episodes = 20
elite_count = 2 #round(0.03 * population_count) #Percentage of the population considered the best or elites
mutation_rate = 1.0
mutation_sigma = 0.05
crossover_rate = 0.0
lr = 0.01
successful = 200 #Stopping condition. As soon as the mean is 200, the best genome is returned and the program exits. It's 15 points over the minimum requirement to be considered successful so that the best genome saved is more reliable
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

            #Mutation
            #Made a child have a 7% chance to have every single parameter mutated at the same time
            #if torch.rand(1) < mutation_rate:
            #child += torch.randn_like(child) #Generate new weights where each weight is a random number from the normal distribution and use that to mutate each weight of the network


        else:
            #pass #Doesn't break out of the loop, only makes it retry the crossover attempt
            child = parent1.clone()

        # Mutation happens regardless of crossover
        mutating_parameters = torch.rand_like(child) < mutation_rate  # Every parameter has a 10% chance to be selected
        mutation_strength = torch.randn_like(child) * mutation_sigma # Selected parameters receive noise added to their weight within .05 standard dev.
        child = child + mutating_parameters * mutation_strength # Applies selected parameters and noise to the child
        new_population.append(child) #Add child to the population
    return new_population


if __name__ == "__main__":
    controller = RNN()
    n_params = len(parameters_to_vector(controller.parameters()))  # The number of parameters of the network

    # Initial configuration of the weights
    population= [
        parameters_to_vector(RNN().parameters())
        .detach().clone()
        for _ in range(population_count)
    ]
    """
    population = [
        torch.randn(n_params) for i in range(
        population_count)
    ]  # Random values from the standard normal distribution. One element(genome) represents all weights of the neural network
    """
    #best_fitness = 180
    for generation in range(1, n_generations + 1): #Finding the best genome
        scores = torch.tensor([fitness(controller, genome) for genome in population]) #Reward associated with each genome from the population

        best_score = scores.max().item() #Best average of the current generation
        mean_score = scores.mean().item() #Mean of all averages of the current generation
        print(f"Generation #{generation} with the best reward {best_score} and a mean of {mean_score}.")

        if best_score >= successful:
            best_fitness = best_score
            best_genome = population[torch.argmax(scores)]
            vector_to_parameters(best_genome, controller.parameters()) #Using the best genome for the controller
            torch.save(controller.state_dict(), "rnn_params.pt") #Saving the weights and biases
            print("Weights found successfully!")
        population = next_generation(population, scores) #Build next generation
    env.close()
