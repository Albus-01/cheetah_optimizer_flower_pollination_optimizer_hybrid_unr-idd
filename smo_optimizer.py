import numpy as np
import random
from scipy.special import gamma

def levy_flight(beta=1.5):
    r1 = random.uniform(0, 1)
    r2 = random.uniform(0, 1)
    sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    levy = 0.01 * r1 * sigma / (abs(r2) ** (1 / beta))
    return levy

def initialize_positions(bounds, n_agents):
    return np.random.uniform(bounds[:, 0], bounds[:, 1], (n_agents, bounds.shape[0]))

def flower_pollination(positions, best_global, bounds, iterations, gamma_val, lambda_val, p, objective_function):
    min_values = bounds[:, 0]
    max_values = bounds[:, 1]
    
    for _ in range(iterations):
        for i in range(len(positions)):
            if random.uniform(0, 1) < p:
                L = levy_flight(lambda_val)
                step = gamma_val * L * (positions[i] - best_global)
                new_pos = positions[i] + step
            else:
                j, k = random.sample(range(len(positions)), 2)
                epsilon = random.uniform(0, 1)
                new_pos = positions[i] + epsilon * (positions[j] - positions[k])
            
            new_pos = np.clip(new_pos, min_values, max_values)
            
            if objective_function(new_pos) < objective_function(positions[i]):
                positions[i] = new_pos
            
            if objective_function(new_pos) < objective_function(best_global):
                best_global = new_pos
    return best_global, positions

def cheetah_optimization(cheetahs, bounds, n_iterations, alpha, beta, delta, objective_function):
    best_position = cheetahs[np.argmin([objective_function(c) for c in cheetahs])]
    best_score = objective_function(best_position)
    
    for i in range(n_iterations):
        scores = np.array([objective_function(c) for c in cheetahs])
        
        if np.min(scores) < best_score:
            best_score = np.min(scores)
            best_position = cheetahs[np.argmin(scores)]
        
        new_cheetahs = np.zeros_like(cheetahs)
        for j in range(len(cheetahs)):
            r = np.random.rand()
            if r < alpha:
                s = np.random.rand()
                if s < 0.5:
                    f = np.random.choice([np.sin, np.cos, np.tan])
                    leader = cheetahs[np.argmin(scores)]
                    new_cheetahs[j] = leader + f((i + 1) / n_iterations) * (leader - cheetahs[j])
                else:
                    new_cheetahs[j] = cheetahs[j] + np.random.uniform(-0.01, 0.01, size=bounds.shape[0])
            elif r < alpha + beta:
                new_cheetahs[j] = cheetahs[j] + np.random.rand() * (best_position - cheetahs[j])
            else:
                new_cheetahs[j] = cheetahs[0] + np.random.uniform(-delta, delta, size=bounds.shape[0])
            
            new_cheetahs[j] = np.clip(new_cheetahs[j], bounds[:, 0], bounds[:, 1])
        cheetahs = new_cheetahs
        print(f'Iteration {i+1}/{n_iterations} | Cheetah Best Score: {best_score}')
        
    return best_position, best_score, cheetahs

def hybrid_optimizer(bounds, n_agents, n_iterations_coa, n_iterations_fpa, objective_function, **kwargs):
    positions = initialize_positions(bounds, n_agents)
    
    scores = [objective_function(pos) for pos in positions]
    best_position = np.copy(positions[np.argmin(scores)])
    
    print("--- Starting Global Exploration with FPA ---")
    best_position, positions = flower_pollination(
        positions, best_position, bounds, n_iterations_fpa, 
        kwargs['gamma_val'], kwargs['lambda_val'], kwargs['p'], objective_function
    )
    
    print("\n--- Starting Local Exploitation with COA ---")
    best_position, best_score, _ = cheetah_optimization(
        positions, bounds, n_iterations_coa, 
        kwargs['alpha'], kwargs['beta'], kwargs['delta'], objective_function
    )
    
    return best_position, best_score