import numpy as np
import time
import torch
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

from RNNxGenetic_Algorithm import RNN

@torch.no_grad()
def evaluate_model(controller, n_episodes, seed, video_prefix):
    env = gym.make('LunarLander-v3', render_mode='rgb_array')
    env = RecordVideo(
        env,
        video_folder='./videos/',
        name_prefix=video_prefix + 'evaluation_',
        episode_trigger=lambda x: (x+1) % 25 == 0,
    )  # Record video every 25 episodes
    controller.eval()
    rewards = []
    episode_lengths = []

    for episode in range(n_episodes):
        state, _ = env.reset(seed=seed+episode)
        hidden_state = controller.init_hidden()
        finished = False
        total_reward = 0
        steps = 0

        while not finished:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            action_scores, hidden_state = controller(state_tensor, hidden_state)
            action = torch.argmax(action_scores).item()
            state, reward, terminated, truncated, _ = env.step(action)
            finished = terminated or truncated
            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        episode_lengths.append(steps)
        print(
            f"Episode {episode+1} finished in {steps} steps."
            f"Reward = {total_reward:.2f}"
        )
    env.close()
    return np.array(rewards), np.array(episode_lengths)

def load_controller(path):
    controller = RNN()
    controller.load_state_dict(
        torch.load(path, weights_only=True),
    )
    controller.eval()
    return controller

if __name__ == "__main__":
    baseline_controller = load_controller('./baseline_params.pt')
    evolving_controller = load_controller('./evolved_params.pt')

    baseline_rewards, baseline_episode_lengths = evaluate_model(
        baseline_controller,
        n_episodes=100,
        seed=42,
        video_prefix="baseline_"
    )
    time.sleep(2) # Window to allow time for env to save videos
    evolving_rewards, evolving_episode_lengths = evaluate_model(
        evolving_controller,
        n_episodes=100,
        seed=42,
        video_prefix="evolved_"
    )
    time.sleep(2) # Window to allow time for env to save videos


    print("Evaluation Results: (Baseline Model) vs (Evolved Model)")
    print(f"Mean reward:\n    "
          f"Baseline: {np.mean(baseline_rewards)},\n    "
          f"Evolved:  {np.mean(evolving_rewards)}")
    print(f"Best reward:\n    "
          f"Baseline: {np.max(baseline_rewards)},\n    "
          f"Evolved:  {np.max(evolving_rewards)}")
    print(f"Mean Episode Length:\n    "
          f"Baseline: {np.mean(baseline_episode_lengths)},\n    "
          f"Evolved:  {np.mean(evolving_episode_lengths)}")
    print(f"Rewards Above Threshold (200):\n    "
          f"Baseline: {np.mean(baseline_rewards >= 200) * 100}%,\n    "
          f"Evolved:  {np.mean(evolving_rewards >= 200) * 100}%")

    print("\nMean Reward Difference:", np.mean(evolving_rewards - baseline_rewards))
    np.savez(
        "RNN_baseline_vs_evolution_evaluation_benchmark.npz",
        baseline_rewards=baseline_rewards,
        baseline_episode_lengths=baseline_episode_lengths,
        evolving_rewards=evolving_rewards,
        evolving_episode_lengths=evolving_episode_lengths,
    )
    plt.figure(figsize=(8, 6))
    plt.boxplot(
        [baseline_rewards, evolving_rewards],
        tick_labels=['Baseline Model', 'Evolved Model'],
        showmeans=True,
    )
    plt.axhline(
        y=200,
        color='green',
        linestyle='--',
        label='Reward Threshold',
        alpha=0.5,
    )

    plt.title("Fixed Initial Configuration RNN versus RNN with Evolutionary Algorithm")
    plt.ylabel("Reward")
    plt.xlabel("Model")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('./baseline_vs_evolved_boxplot.png')
    plt.show()
