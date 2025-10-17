import gymnasium
from gymnasium import spaces
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import json
import multiprocess as mp

class CustomMazeEnv(gymnasium.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, n, m, obstacles, wind_strengths=[0,0,0,1,1,1,2,2,1,0], start=(0, 0), goal=(0, 0), grid_type="A", action_mode="4-actions"):
        super(CustomMazeEnv, self).__init__()
        self.n = n  # Number of rows
        self.m = m  # Number of columns
        self.start = start
        self.goal = goal
        self.state = start
        self.type = grid_type
        if grid_type == "A":
            self.obstacles = obstacles # List of tuples (row, col) of obstacles
            self.wind_strengths = None
        elif grid_type == "B":
            self.obstacles = None
            self.wind_strengths = wind_strengths

        self.action_mode = action_mode
        # Extend action space for multiple agents
        if action_mode == '4-actions':
            self.action_space = spaces.Discrete(4)  # 4 actions: up, down, left, right
        elif action_mode == '8-actions':
            self.action_space = spaces.Discrete(8) # 8 actions: up, down, left, right, upper left, upper right, down left, down right
         
        self.observation_space = spaces.Discrete(n * m)
        
        self.reward_grid = np.full((n, m), -1.0)
        self.reward_grid[goal] = 1.0

        if self.obstacles:
            for obstacle in self.obstacles:
                self.reward_grid[obstacle] = 0.0

        self.P = {s: {a: [] for a in range(self.action_space.n)} for s in range(self.observation_space.n)}
        self.init_transition_matrix()

    
    def init_transition_matrix(self):
    
        if self.action_mode == '4-actions':
            direction_map =  {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        elif self.action_mode == '8-actions':
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (-1, -1), 5: (-1, 1), 6: (1, -1), 7: (1, 1)}
        
        goal_state = self.goal[0] * self.m + self.goal[1]  # Convert goal position to state index
        
        for state in range(self.observation_space.n):
            row, col = state // self.m, state % self.m
            if self.reward_grid[row, col] == 0:
                continue  # No transitions from obstacles

            for action in range(self.action_space.n):
                for _, move in direction_map.items():
                    new_row, new_col = row + move[0], col + move[1]
                    if self.type == 'B':
                        # Apply wind effect if within bounds
                        if 0 <= new_col < self.m:
                            wind_effect = self.wind_strengths[new_col]
                            new_row -= wind_effect  # Upward wind decreases row index

                        # Ensure we stay within grid bounds
                        new_row = max(0, min(new_row, self.n - 1))
                        new_col = max(0, min(new_col, self.m - 1))
                    if 0 <= new_row < self.n and 0 <= new_col < self.m and self.reward_grid[new_row, new_col] != 0.0:
                        next_state = new_row * self.m + new_col
                        reward = self.reward_grid[new_row, new_col]
                        is_done = (next_state == goal_state)  # Set done to True if next state is the goal
                        self.P[state][action].append((1/self.action_space.n, next_state, reward, is_done))
                    else:
                        # Add the current state as the resulting state if moving out of bounds or into an obstacle
                        self.P[state][action].append((1/self.action_space.n, state, -1.0, False))


    def step(self, action):
        transitions = self.P[mapping_coordinates(self.m, self.state)][action]
        idx = np.random.choice(len(transitions), p=[t[0] for t in transitions])
        prob, next_state, reward, done = transitions[idx]
        self.state = next_state
        return prob, next_state, reward, done, {}


    def reset(self):
        self.state = self.start
        return self.state

    def render(self, mode='human'):
        grid = np.zeros((self.n, self.m))
        for i in range(self.n):
            for j in range(self.m):
                if (i * self.m + j) == mapping_coordinates(self.m, self.state):
                    print('A', end=' ')
                elif self.reward_grid[i, j] == 0:
                    print('|', end=' ')
                elif self.reward_grid[i, j] == 1:
                    print('X', end=' ')
                else:
                    print('.', end=' ')
            print()
        if self.type == 'B':
            for w in self.wind_strengths:
                print(str(w), end=' ')
        print()


def mapping_coordinates(ncols, coordinate)->int:
    if isinstance(coordinate, int):
        return coordinate
    return coordinate[0] * ncols + coordinate[1]

def compute_value_iteration(env, gamma=0.9, eps=1e-4):
    V = np.zeros(env.observation_space.n)  # Initialize state value function
    steps = 0
    while True:
        V_next = np.copy(V)
        for state in range(env.observation_space.n):
            best_value = float('-inf')
            for action in range(env.action_space.n):
                total = 0
                for prob, next_state, reward, _ in env.P[state][action]:
                    total += prob * (reward + gamma * V[next_state])
                best_value = max(best_value, total)
                
            V_next[state] = best_value
            steps += 1

        if np.max(np.abs(V_next - V)) < eps:  # Check for convergence
            print("Value Converged!")
            break
        V = V_next

    return V, steps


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

def double_eps_greedy(Q1, Q2, state, epsilon):
    # Combines both Q-tables to determine the best action
    if np.random.rand() < epsilon:
        return np.random.randint(len(Q1[state]))
    else:
        # Use average of Q1 and Q2 for decision making
        return np.argmax(Q1[state] + Q2[state])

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

def run_episodes_DQL(env, Q1, Q2, num_episodes, to_print=False):
    total_reward = 0
    rewards = []
    for _ in tqdm(range(num_episodes), "Test Episodes", position=1, leave=True):
        state = env.reset()[0]
        done = False
        while not done:
            action = np.argmax(Q1[state] + Q2[state])
            _, state, reward, done, _ = env.step(action)
            total_reward += reward
    rewards.append(total_reward)
    if to_print:
        print(f"Average Test Reward: {np.mean(rewards)}")
    return np.mean(rewards), np.std(total_reward)

def Q_learning(env, lr=0.01, num_episodes=10000, eps=0.3, gamma=0.95, eps_decay=0.00005, test_policy=False, play=False):
    nA = env.action_space.n
    nS = env.observation_space.n

    # Initialize the Q matrix
    # Q: matrix nS*nA where each row represent a state and each colums represent a different action
    Q = np.zeros((nS, nA))
    games_reward = []
    test_rewards = []
    std_devs = []
    convergence_time = []
    steps_per_episode = []

    for ep in tqdm(range(num_episodes), "Q-learning Episodes", position=0, leave=True):
        state = env.reset()[0]
        done = False
        total_reward = 0
        steps = 0
        old_Q = np.copy(Q)

        # decay the epsilon value until it reaches the threshold of 0.01
        # if eps > 0.01:
        #     eps -= eps_decay

        # loop the main body until the environment stops
        while not done:
            # select an action following the eps-greedy policy
            action = eps_greedy(Q, state, eps)
            _, next_state, rew, done, _  = env.step(action) # Take one step in the environment
            if play:
                time.sleep(.1)
                env.render()
            # Q-learning update the state-action value (get the max Q value for the next state)
            Q[state][action] = (1-lr) * Q[state][action] + lr * (rew + gamma*np.max(Q[next_state, :]))
            steps +=1
            state = next_state
            total_reward += rew
            
        if rmse(Q, old_Q) < 5e-3:
            convergence_time.append(ep)
            #break
        
        games_reward.append(total_reward)
        steps_per_episode.append(steps)
        
        if test_policy == True:
            # Test the policy every 50 episodes and print the results
            if (ep % 50) == 0:
                mean_reward, std_dev = run_episodes(env, Q, int(num_episodes/10), to_print=True)
                #print("Episode:{:5d}  Eps:{:2.4f}  Rew:{:2.4f}".format(ep, eps, test_rew))
                test_rewards.append(mean_reward)
                std_devs.append(std_dev)
        else:
            test_rewards = 0
                
    average_steps = np.mean(steps_per_episode)
    if not convergence_time:
        convergence_time.append(0)
    return Q, games_reward, convergence_time[0], average_steps, test_rewards, std_devs

def SARSA(env, lr=0.01, num_episodes=10000, eps=0.3, gamma=0.95, eps_decay=0.00005, test_policy=False, play=False):
    nA = env.action_space.n
    nS = env.observation_space.n

    # Initialize the Q matrix
    # Q: matrix nS*nA where each row represent a state and each colums represent a different action
    Q = np.zeros((nS, nA))
    games_reward = []
    test_rewards = []
    std_devs = []
    convergence_time = []
    steps_per_episode = []


    for ep in tqdm(range(num_episodes), "SARSA Episodes", position= 0, leave=False):
        state = env.reset()[0]
        done = False
        total_reward = 0
        steps = 0
        old_Q = np.copy(Q)
        # decay the epsilon value until it reaches the threshold of 0.01
        # if eps > 0.01:
        #     eps -= eps_decay

        action = eps_greedy(Q, state, eps) 

        # loop the main body until the environment stops
        while not done:
            _, next_state, rew, done, _ = env.step(action) # Take one step in the environment
            if play:
                time.sleep(.1)
                env.render()
            # choose the next action (needed for the SARSA update)
            next_action = eps_greedy(Q, next_state, eps)
            
            # SARSA update
            Q[state][action] = (1-lr) * Q[state][action] + lr * (rew + gamma*(Q[next_state][next_action]))
            steps +=1
            state = next_state
            action = next_action
            total_reward += rew
        
        if rmse(Q, old_Q) < 5e-3:
            convergence_time.append(ep)
            #break
            
        games_reward.append(total_reward)
        steps_per_episode.append(steps)

        if test_policy == True:
            # Test the policy every 50 episodes and print the results
            if (ep % 50) == 0:
                mean_reward, std_dev = run_episodes(env, Q, int(num_episodes/10), to_print=True)
                #print("Episode:{:5d}  Eps:{:2.4f}  Rew:{:2.4f}".format(ep, eps, test_rew))
                test_rewards.append(mean_reward)
                std_devs.append(std_dev)

    average_steps = np.mean(steps_per_episode)
    if not convergence_time:
        convergence_time.append(0)
    return Q, games_reward, convergence_time[0], average_steps, test_rewards, std_devs

def Double_Q_learning(env, lr=0.01, num_episodes=10000, eps=0.3, gamma=0.95, eps_decay=0.00005, test_policy=False, play=False):
    nA = env.action_space.n
    nS = env.observation_space.n

    # Initialize two Q matrices
    Q1 = np.zeros((nS, nA))
    Q2 = np.zeros((nS, nA))
    games_reward = []
    test_rewards = []
    std_devs = []
    convergence_time = []
    steps_per_episode = []
    old_Q1 = np.copy(Q1)
    old_Q2 = np.copy(Q2)
    
    for ep in tqdm(range(num_episodes), "Double Q-learning Episodes", position=0, leave=True):
        state = env.reset()[0]
        done = False
        total_reward = 0
        steps = 0
        
        while not done:
            action = double_eps_greedy(Q1, Q2, state, eps)
            _, next_state, reward, done, _ = env.step(action) # Take one step in the environment
            if play:
                time.sleep(.1)
                env.render()

            if np.random.rand() < 0.5:  # Randomly update Q1 or Q2
                # Update Q1
                best_next_action = np.argmax(Q1[next_state])  # best next action according to Q1
                Q1[state, action] += lr * (reward + gamma * Q2[next_state, best_next_action] - Q1[state, action])
                
            else:
                # Update Q2
                best_next_action = np.argmax(Q2[next_state])  # best next action according to Q2
                Q2[state, action] += lr * (reward + gamma * Q1[next_state, best_next_action] - Q2[state, action])
            
            steps +=1
            state = next_state
            total_reward += reward
            
        if rmse(Q1, old_Q1) < 5e-3:
            convergence_time.append(ep)
            #break
        if rmse(Q2, old_Q2) < 5e-3:
            convergence_time.append(ep)
            #break

        games_reward.append(total_reward)
        steps_per_episode.append(steps)
        eps = max(eps - eps_decay, 0.01)  # Decrement epsilon but maintain a minimum value

        if test_policy and (ep % 50 == 0):
            test_rew, std_dev = run_episodes_DQL(env, Q1, Q2, int(num_episodes/10), to_print=True)
            test_rewards.append(test_rew)
            std_devs.append(std_dev)

    average_steps = np.mean(steps_per_episode)
    if not convergence_time:
        convergence_time.append(0)
    return Q1, Q2, games_reward, convergence_time[0], average_steps, test_rewards, std_devs

def rmse(predictions, targets):
    return np.sqrt(np.mean((predictions - targets) ** 2))


def compute_algorithm(env, specs):
    _, _, QLearning_convergence_time, QLearning_average_steps, QLearning_test_rewards, Qleargning_std_dev = Q_learning(env, lr=specs['lr'], num_episodes=specs['num_episodes'], eps=specs['eps'], gamma=specs['gamma'], test_policy=True)
    _, _, SARSA_convergence_time, SARSA_average_steps, SARSA_test_rewards, SARSA_std_dev = SARSA(env, lr=specs['lr'], num_episodes=specs['num_episodes'], eps=specs['eps'], gamma=specs['gamma'], test_policy=True)
    _, _, _, Double_Q_learning_convergence_time, Double_Q_learning_average_steps, Double_Q_learning_test_rewards, Double_Q_learning_std_dev = Double_Q_learning(env, lr=specs['lr'], num_episodes=specs['num_episodes'], eps=specs['eps'], gamma=specs['gamma'], test_policy=True)
    
    return {
        'Q-Learning': {
            "convergence_time": QLearning_convergence_time,
            "average_steps": QLearning_average_steps,
            "test_rewards": QLearning_test_rewards,
            "std_dev": Qleargning_std_dev
        },
        'SARSA': {
            "convergence_time": SARSA_convergence_time,
            "average_steps": SARSA_average_steps,
            "test_rewards": SARSA_test_rewards,
            "std_dev": SARSA_std_dev
        },
        'Double Q-Learning': {
            "convergence_time": Double_Q_learning_convergence_time,
            "average_steps": Double_Q_learning_average_steps,
            "test_rewards": Double_Q_learning_test_rewards,
            "std_dev": Double_Q_learning_std_dev
        }
    }

def parallel_computation(env, specs):
    # Setup multiprocessing
    pool = mp.Pool(mp.cpu_count())
    jobs = []

    #Prepare tasks
    for start in [(0, 0), (env.n-1, 0), (3, 4)]:
        specs['start'] = start
        for eps in [0.1, 0.5, 0.8]:
            specs['eps'] = eps
            for lr in [0.01, 0.05, 0.2]:
                specs['lr'] = lr
                jobs.append((pool.apply_async(compute_algorithm, (env, specs)), specs)) #Faster
                #jobs.append((compute_algorithm(env, specs), specs)) #Slow
    # Initialize results structure
    results = {start: {eps: {lr: {} for lr in [0.01, 0.05, 0.2]} for eps in [0.1, 0.5, 0.8]} for start in [(0, 0), (env.n-1, 0), (3,4)]}
    
    # Collect results
    for job, specss in jobs:
        result = job.get()
        results[specss['start']][specss['eps']][specss['lr']] = result

    pool.close()
    pool.join()

    return results

if __name__ == "__main__":
    
    """
    specs = {
        "start": (3,0),
        "num_episodes": 1000,
        "lr": 0.2,
        "eps": 0.1,
        "gamma": 0.9
    }
    
    env = CustomMazeEnv(7, 10, obstacles=[(1, 5), (2, 5), (3, 5), (4, 5)], wind_strengths=[0, 0, 0, 1, 1, 1, 2, 2, 1, 0], start=(3, 0), goal=(3, 7), grid_type="B", action_mode="4-actions")
    env.render()
    
    results = parallel_computation(env, specs)
    # Write the results to JSON files
    for start, start_results in results.items():
        for eps, eps_results in start_results.items():
            for lr, alg_results in eps_results.items():
                num_episodes = specs.get('num_episodes', 'unknown')
                gamma = specs.get('gamma', 'unknown')
                filename = f'dumps/experiment_start={start}_num_episodes={num_episodes}_lr={lr}_eps={eps}_gamma={gamma}.json'
                with open(filename, 'w') as f:
                    json.dump(alg_results, f)
    exit()
    
                # plt.figure(figsize=(10, 8))  # Adjust the figure size if needed
                # plt.subplot(2, 2, 1)
                # x_positions = np.arange(3)  # Assuming three algorithms: Q-Learning, SARSA, Double Q-Learning
                # plt.bar(x_positions[0], [QLearning_average_steps], width=0.2, label='Q-Learning')
                # plt.bar(x_positions[1], [SARSA_average_steps], width=0.2, label='SARSA')
                # plt.bar(x_positions[2], [Double_Q_learning_average_steps], width=0.2, label='Double Q-Learning')
                # plt.ylabel('Average Steps')  # Label for y-axis
                # plt.legend()

                # plt.subplot(2, 2, 2)
            
                # plt.bar(x_positions[0], [QLearning_convergence_time], width=0.2, label='Q-Learning')
                # plt.bar(x_positions[1], [SARSA_convergence_time], width=0.2, label='SARSA')
                # plt.bar(x_positions[2], Double_Q_learning_convergence_time, width=0.2, label='Double Q-Learning')
                # plt.ylabel('Convergence Time')  # Label for y-axis
                # plt.legend()

                # plt.subplot(2, 2, 3)
                # plt.plot(QLearning_test_rewards, label='Q-Learning')
                # plt.plot(SARSA_test_rewards, label='SARSA')
                # plt.plot(Double_Q_learning_test_rewards, label='Double Q-Learning')
                # plt.title('Test Rewards')
                # plt.legend()

                # plt.subplot(2, 2, 4)
                # plt.plot(Qleargning_std_dev, label='Q-Learning')
                # plt.plot(SARSA_std_dev, label='SARSA')
                # plt.plot(Double_Q_learning_std_dev, label='Double Q-Learning')
                # plt.title('Standard Deviation')
                # plt.legend()

                # plt.tight_layout()  # Automatically adjusts subplot parameters to give specified padding
                # plt.show()
                # exit()
                """
    specs = {
        "start": (3,0),
        "num_episodes": 1000,
        "lr": 0.02,
        "eps": 0.1,
        "gamma": 0.9
    }

    # Initialize the environment with 8 possible actions
    env = CustomMazeEnv(7, 10, obstacles=[(1, 5), (2, 5), (3, 5), (4, 5)], start=(3, 0), goal=(3, 7), grid_type="B", action_mode="8-actions")

    # Run SARSA algorithm
    SARSA_results = SARSA(env, lr=specs['lr'], num_episodes=specs['num_episodes'], eps=specs['eps'], gamma=specs['gamma'], test_policy=True)

    # Extract SARSA results
    SARSA_convergence_time = SARSA_results[2]
    SARSA_average_steps = SARSA_results[3]

    Q_learning_results = Q_learning(env, lr = specs['lr'], num_episodes=specs['num_episodes'], eps=specs['eps'], gamma=specs['gamma'], test_policy=True)
    
    Q_learning_convergence_time = Q_learning_results[2]
    Q_learning_average_steps = Q_learning_results[3]
    # Plotting
    plt.figure(figsize=(10, 5))

    # Plot Average Steps
    plt.subplot(1, 2, 1)
    plt.plot(SARSA_average_steps, label='SARSA', color='blue')
    plt.plot(Q_learning_average_steps, label='Q-Learning', color='green')
    #plt.xlabel('Episodes')
    plt.ylabel('Average Steps')
    plt.title('SARSA: Average Steps vs. Episodes')

    # Plot Convergence Time
    plt.subplot(1, 2, 2)
    plt.plot(SARSA_convergence_time, label='SARSA', color='red')
    plt.plot(Q_learning_average_steps, label='Q-Learning', color='blue')
    #plt.xlabel('Episodes')
    plt.ylabel('Convergence Time')
    plt.title('SARSA: Convergence Time vs. Episodes')

    plt.tight_layout()
    plt.show()
