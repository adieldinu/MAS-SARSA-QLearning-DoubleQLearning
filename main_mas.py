import gymnasium
from gymnasium import spaces
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import json
import multiprocess as mp


class MASCustomMazeEnv(gymnasium.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, n, m, num_agents, obstacles, wind_strengths, start=None, goal=(0, 0), grid_type="A",
                 action_mode="4-actions"):
        super(MASCustomMazeEnv, self).__init__()
        self.n = n  # Number of rows
        self.m = m  # Number of columns
        self.num_agents = num_agents
        self.goal = goal
        self.grid_type = grid_type
        self.action_mode = action_mode
        self.obstacles = obstacles
        if start is None:
            self.start = [(0, 0)] * num_agents  # Default start positions for all agents
            self.state = start
        else:
            self.start = [start] * num_agents
            self.state = start

        # Observation space for each agent is their position on the grid
        self.observation_space = spaces.Tuple([spaces.Discrete(n * m) for _ in range(num_agents)])
        self.action_space = spaces.Tuple([spaces.Discrete(4) for _ in range(num_agents)])  # Assuming 4-action mode for simplicity

        # Initialize grid and transition probabilities
        self.init_grid(obstacles, wind_strengths)
        self.init_transition_matrix()

    def init_grid(self, obstacles, wind_strengths):
        # Initialize the reward grid with default values
        self.grid = np.full((self.n, self.m), -1.0)  # Default reward for non-goal, non-obstacle cells
        self.grid[self.goal[0], self.goal[1]] = 1.0  # Set the reward for the goal position

        if self.grid_type == "A":
            # Place obstacles on the grid
            for obstacle in obstacles:
                self.grid[obstacle] = 0.0  # Set reward for obstacles to 0 to indicate impassability
        elif self.grid_type == "B":
            # Apply wind strengths, for now let's assume they only affect vertical movement
            self.wind_strengths = np.zeros(self.m, dtype=int)
            for idx, strength in enumerate(wind_strengths):
                self.wind_strengths[idx] = strength

    def init_transition_matrix(self):
        # This dictionary holds the transition probabilities
        self.P = {}
        if self.action_mode == '4-actions':
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        elif self.action_mode == '8-actions':
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (-1, -1), 5: (-1, 1), 6: (1, -1),
                             7: (1, 1)}

        for state in range(self.n * self.m):
            self.P[state] = {}
            row, col = state // self.m, state % self.m

            # Continue if the current cell is an obstacle
            if self.grid[row][col] == 0.0:
                continue

            for action in range(4):  # Assuming 4 actions: right, down, left, up
                self.P[state][action] = []
                move = direction_map[action]
                new_row, new_col = row + move[0], col + move[1]

                # Check wind effect for grid type B
                if self.grid_type == "B" and 0 <= new_col < self.m:
                    new_row -= self.wind_strengths[new_col]  # Wind affects the vertical position

                # Boundary check and obstacle check
                if 0 <= new_row < self.n and 0 <= new_col < self.m and self.grid[new_row, new_col] != 0.0:
                    next_state = new_row * self.m + new_col
                    reward = self.grid[new_row, new_col]
                    is_done = next_state == self.goal[0] * self.m + self.goal[1]

                    self.P[state][action].append((1 / self.action_space[0].n, next_state, reward, is_done))
                else:
                    # Stay in the same state if out of bounds or moving into an obstacle
                    self.P[state][action].append((1 / self.action_space[0].n, state, -1.0, False))

    def step(self, actions):
        # Ensure that the number of actions does not exceed the number of agents
        valid_actions = actions[:len(self.state)]

        new_positions = []
        rewards = []
        done = []

        for agent_idx, action in enumerate(valid_actions):
            current_pos = self.state[agent_idx]
            new_pos = self.calculate_new_position(current_pos, action)
            row, col = new_pos

            if (row, col) == self.goal:
                rewards.append(1)  # Reward for reaching the goal
                done.append(True)  # This agent is done
            else:
                if self.grid[row, col] != 0:  # Check if the new position is valid
                    new_positions.append(new_pos)
                    rewards.append(-1)  # Penalty for not reaching the goal
                    done.append(False)  # This agent is not done
                else:
                    # Handle invalid move; revert to previous position
                    new_positions.append(current_pos)
                    rewards.append(-1)  # Penalty for hitting an obstacle
                    done.append(False)  # This agent is not done

        self.state = tuple(new_positions)
        return self.state, rewards, done, {}

    def calculate_new_position(self, current_pos, action):
        row, col = current_pos
        move = [(0, 1), (1, 0), (0, -1), (-1, 0)][action]  # Right, down, left, up
        new_row, new_col = row + move[0], col + move[1]

        # Check bounds and obstacles
        if 0 <= new_row < self.n and 0 <= new_col < self.m and self.grid[new_row, new_col] != 0:
            return divmod(new_row * self.m + new_col, self.m)

        return current_pos
    def reset(self):
        self.state = tuple(self.start)
        return self.state

    def render(self):
        grid_display = np.full((self.n, self.m), '.', dtype=str)  # Initialize the display grid with '.'

        # Mark the goal and obstacles on the grid
        for i in range(self.n):
            for j in range(self.m):
                if (i, j) == self.goal:
                    grid_display[i][j] = 'X'  # Goal position
                elif (i, j) in self.obstacles:
                    grid_display[i][j] = '|'  # Obstacles

        # Iterate over each agent's position to update the grid display
        for pos in self.state:
            row, col = pos

            if (row, col) != self.goal:
                grid_display[row][col] = 'A'  # Mark with 'A' if an agent is at a non-goal position

        # Print the grid to the console
        print("\n".join(" ".join(row) for row in grid_display))
        print()

def greedy(Q, s):
    '''
    Greedy policy

    return the index corresponding to the maximum action-state value
    '''
    return np.argmax(Q[s, :])

def eps_greedy(Q, s, eps=0.1):
    '''
    Epsilon greedy policy
    '''
    if np.random.uniform(0,1) < eps:
        # Choose a random action
        #return np.random.randint(Q.shape[1])
        return env.action_space.sample()
    else:
        # Choose the action of a greedy policy
        return greedy(Q, s)


def rmse(predictions, targets):
    return np.sqrt(np.mean((predictions - targets) ** 2))


# Define the Q-learning function for multi-agent environment
def multi_agent_Q_learning(env, lr=0.01, num_episodes=10000, eps=0.3, gamma=0.95, eps_decay=0.00005, test_policy=False, play=False):
    num_agents = env.num_agents
    nA = env.action_space.n
    nS = env.observation_space[0].n  # Assuming all agents share the same state space

    # Initialize the Q matrix for each agent
    Q = [np.zeros((nS, nA)) for _ in range(num_agents)]
    games_reward = []
    test_rewards = []
    std_devs = []
    convergence_time = []
    steps_per_episode = []

    for ep in tqdm(range(num_episodes), "Q-learning Episodes", position=0, leave=True):
        obs = env.reset()
        done_n = [False for _ in range(num_agents)]
        total_reward = 0
        steps = 0
        old_Q = [np.copy(q) for q in Q]

        while not all(done_n):
            actions = [eps_greedy(Q[i], obs[i], eps) for i in range(num_agents)]
            next_obs, rewards, done_n, _ = env.step(actions)
            total_reward += sum(rewards)
            steps += 1

            # Q-learning update for each agent
            for i in range(num_agents):
                Q[i][obs[i]][actions[i]] = (1 - lr) * Q[i][obs[i]][actions[i]] + lr * (rewards[i] + gamma * np.max(Q[i][next_obs[i]]))

            obs = next_obs

        # Check for convergence
        if all(rmse(Q[i], old_Q[i]) < 5e-3 for i in range(num_agents)):
            convergence_time.append(ep)

        games_reward.append(total_reward)
        steps_per_episode.append(steps)

        if test_policy:
            if ep % 50 == 0:
                mean_reward, std_dev = run_episodes(env, Q, int(num_episodes / 10), to_print=True)
                test_rewards.append(mean_reward)
                std_devs.append(std_dev)
        else:
            test_rewards = 0

    average_steps = np.mean(steps_per_episode)
    if not convergence_time:
        convergence_time.append(0)
    return Q, games_reward, convergence_time[0], average_steps, test_rewards, std_devs


def run_episodes(env, Q, num_episodes=100, to_print=False):
    '''
    Run some episodes to test the policy
    '''
    tot_rew = []
    max_steps = 1000

    for _ in tqdm(range(num_episodes), "Test Episodes", position=1, leave=True):
        done = False
        game_rew = 0
        state = env.reset()[0]
        steps = 0 

        while not done and steps < max_steps:
            
            # select a greedy action            
            action = greedy(Q, state)
        
            _, next_state, rew, done, _ = env.step(action)
            state = next_state
            game_rew += rew 
            steps+= 1

            if done:
                state = env.reset()[0]
                tot_rew.append(game_rew)
            elif state == next_state and steps == max_steps - 1:
                done = True
                tot_rew.append(game_rew)
            
    if to_print:
        print('Mean score: %.3f of %i games!'%(np.mean(tot_rew), num_episodes))

    return np.mean(tot_rew), np.std(tot_rew)

# Update the eps_greedy function to handle multiple agents
def eps_greedy(Q, s, eps=0.1):
    if np.random.uniform(0, 1) < eps:
        return np.random.randint(Q.shape[1])
    else:
        return greedy(Q, s)


if __name__=="__main__":
    env = MASCustomMazeEnv(7, 10, 10, [(1,5), (2,5), (3,5), (4,5)], [0,0,0,1,1,1,2,2,1,0], (3, 0), (3,7), 'A', '4-actions')
    env.reset()
    env.render()

    num_agents = env.num_agents
    all_Q = []
    all_rewards = []
    all_convergence_times = []
    all_average_steps = []

    for agent_idx in range(num_agents):
        Q, games_reward, convergence_time, average_steps, _, _ = multi_agent_Q_learning(env, lr=0.01, num_episodes=10000, eps=0.3, gamma=0.95, eps_decay=0.00005)
        all_Q.append(Q)
        all_rewards.append(games_reward)
        all_convergence_times.append(convergence_time)
        all_average_steps.append(average_steps)
    # done_n = [False for _ in range(env.num_agents)]
    # ep_reward = 0

    # obs_n = env.reset()
    # while not all(done_n):
    #     env.render()
    #     time.sleep(.1)
    #     obs_n, reward_n, done_n, _ = env.step(env.action_space.sample())
    #     ep_reward += sum(reward_n)
    #     if sum(done_n) > 0:
    #         print(f'One agent reached the goal!')
    # env.render()
    # env.close()