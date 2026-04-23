import numpy as np
import pandas as pd
from benchmark import benchmark_functions, set_bounds, N, T, dim, benchmark_names, SpaceBound, Levy

for idx in range(6):  # Chỉ chạy 6 hàm
    lb, ub = set_bounds(idx, dim)

PopPos_init = np.random.rand(N, dim) * (ub - lb) + lb
PopPos_init1 = PopPos_init.copy()
PopPos_init2 = PopPos_init.copy() #PA1
PopPos_init3 = PopPos_init.copy() #PA2
PopPos_init4 = PopPos_init.copy() #PA3
PopPos_init5 = PopPos_init.copy() #PA4
PopPos_init6 = PopPos_init.copy() #PA5
PopPos_init7 = PopPos_init.copy() #PA5
    
# ARO----------------------------------------------------------------------------------
def ARO(N, T, lb, ub, dim, fobj, PopPos_init):
    PopPos2 = PopPos_init.copy()
    fitness_drawARO = []
    pop_fit = np.array([fobj(PopPos2[i, :]) for i in range(N)])

    best_f = float('inf')
    best_x = None
    for i in range(N):
        if pop_fit[i] <= best_f:
            best_f = pop_fit[i]
            best_x = PopPos2[i, :]

    fitness_log = []

    for it in range(T):
        direct1 = np.zeros((N, dim))
        direct2 = np.zeros((N, dim))
        theta = 2 * (1 - (it + 1) / T)
        for i in range(N):
            L = (np.e - np.exp((((it + 1) - 1) / T) ** 2)) * np.sin(2 * np.pi * np.random.rand())
            rd = np.floor(np.random.rand() * dim)
            rand_dim = np.random.permutation(dim)
            direct1[i, rand_dim[:int(rd)]] = 1
            c = direct1[i, :]
            R = L * c
            A = 2 * np.log(1 / np.random.rand()) * theta
            if A > 1:
                K = np.r_[0:i, i + 1:N]
                RandInd = K[np.random.randint(0, N - 1)]
                newPopPos = PopPos2[RandInd, :] + R * (PopPos2[i, :] - PopPos2[RandInd, :]) + 0.5 * (0.05 + np.random.rand()) * np.random.randn()
            else:
                ttt = int(np.floor(np.random.rand() * dim))
                direct2[i, ttt] = 1
                gr = direct2[i, :]
                H = ((T - (it + 1) + 1) / T) * np.random.randn()
                b = PopPos2[i, :] + H * gr * PopPos2[i, :]
                newPopPos = PopPos2[i, :] + R * (np.random.rand() * b - PopPos2[i, :])

            newPopPos = SpaceBound(newPopPos, ub, lb)
            newPopFit = fobj(newPopPos)
            if newPopFit < pop_fit[i]:
                pop_fit[i] = newPopFit
                PopPos2[i, :] = newPopPos

            if pop_fit[i] < best_f:
                best_f = pop_fit[i]
                best_x = PopPos2[i, :]
        fitness_drawARO.append(best_f)

        if (it + 1) % 5 == 0:
            fitness_log.append({'Iteration': it + 1, 'Best_Fitness': best_f})

    return fitness_drawARO, PopPos2, fitness_log

#-------------------------------------------------------------------------------------
def run_aro_adjusted():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        fobj = lambda x: benchmark_functions(x, idx)
        PopPos_init = np.random.rand(N, dim) * (ub - lb) + lb
        _, _, fitness_log = ARO(N, T, lb, ub, dim, fobj, PopPos_init)
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    pd.concat(all_results).to_csv('aro.csv', index=False)

# APO----------------------------------------------------------------------------------
def APO(N, T, lb, ub, dim, fobj, PopPos_init):
    if PopPos_init is None:
        PopPos = np.random.rand(N, dim) * (ub - lb) + lb
    else:
        PopPos = PopPos_init.copy()
    PopPos1 = PopPos.copy()
    fitness_drawAPO = []
    PopFit = np.array([fobj(PopPos1[i, :]) for i in range(N)])

    BestF = float('inf')
    BestX = None
    for i in range(N):
        if PopFit[i] <= BestF:
            BestF = PopFit[i]
            BestX = PopPos1[i, :]

    fitness_log = []

    for It in range(T):
        rand = np.random.rand()
        for i in range(N):
            theta1 = (1 - It / T)
            B = 2 * np.log(1 / rand) * theta1

            if B > 0.5:
                for _ in range(T):
                    K = [j for j in range(N) if j != i]
                    if not K:
                        break
                    RandInd = np.random.choice(K)
                    step1 = PopPos[i] - PopPos[RandInd]
                    if np.linalg.norm(step1) != 0:
                        break
                else:
                    continue
                R = 0.5 * (0.05 + rand) * np.random.normal(0, 1)
                Y = PopPos1[i, :] + 0.01 * Levy(dim) * step1 + R
                step2 = (rand - 0.5) * np.pi
                S = np.tan(step2)
                Z = Y * S

                Y = SpaceBound(Y, ub, lb)
                Z = SpaceBound(Z, ub, lb)
                NewPop = np.array([Y, Z])
                NewPopFit = np.array([fobj(Y), fobj(Z)])
                sorted_indexes = np.argsort(NewPopFit)
                newPopPos = NewPop[sorted_indexes[0], :]

            else:
                F = 0.5
                K = [j for j in range(N) if j != i]
                for _ in range(T):
                    available_indices = [j for j in range(N) if j != i]
                    if len(available_indices) < 3:
                        continue
                    RandInd = np.random.choice(available_indices, 3, replace=False)
                    step1 = PopPos[RandInd[1]] - PopPos[RandInd[2]]
                    if np.linalg.norm(step1) != 0:
                        break
                    else:
                        continue

                if rand < 0.5:
                    W = PopPos1[RandInd[0], :] + F * step1
                else:
                    W = PopPos1[RandInd[0], :] + F * 0.01 * Levy(dim) * step1
                f = 0.1 * (rand - 1) * ((T - It) / T)
                Y = (1 + f) * W
                for _ in range(T):
                    rand_leader_index1 = np.random.randint(0, N)
                    rand_leader_index2 = np.random.randint(0, N)
                    X_rand1 = PopPos1[rand_leader_index1, :]
                    X_rand2 = PopPos1[rand_leader_index2, :]
                    step2 = X_rand1 - X_rand2
                    if np.linalg.norm(step2) != 0 and not np.array_equal(X_rand1, X_rand2):
                        break
                    else:
                        continue
                Epsilon = np.random.uniform(0, 1)
                if rand < 0.5:
                    Z = PopPos1[i, :] + Epsilon * step2
                else:
                    Z = PopPos1[i, :] + F * 0.01 * Levy(dim) * step2

                W = SpaceBound(W, ub, lb)
                Y = SpaceBound(Y, ub, lb)
                Z = SpaceBound(Z, ub, lb)
                NewPop = np.array([W, Y, Z])
                NewPopFit = np.array([fobj(W), fobj(Y), fobj(Z)])
                sorted_indexes = np.argsort(NewPopFit)
                newPopPos = NewPop[sorted_indexes[0], :]

            newPopPos = SpaceBound(newPopPos, ub, lb)
            newPopFit = fobj(newPopPos)
            if newPopFit < PopFit[i]:
                PopFit[i] = newPopFit
                PopPos1[i, :] = newPopPos

        for i in range(N):
            if PopFit[i] < BestF:
                BestF = PopFit[i]
                BestX = PopPos1[i, :]
        fitness_drawAPO.append(BestF)

        if (It + 1) % 5 == 0:
            fitness_log.append({'Iteration': It + 1, 'Best_Fitness': BestF})
    return fitness_drawAPO, PopPos1, fitness_log

#-------------------------------------------------------------------------------------
def run_apo_adjusted():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        fobj = lambda x: benchmark_functions(x, idx)
        PopPos_init = np.random.rand(N, dim) * (ub - lb) + lb
        _, _, fitness_log = APO(N, T, lb, ub, dim, fobj, PopPos_init1)
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    pd.concat(all_results).to_csv('apo.csv', index=False)

# PA1----------------------------------------------------------------------------------
def run_apo_aro():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        fobj = lambda x: benchmark_functions(x, idx)
        
        # Chạy APO trước
        _, PopPos_APO, fitness_log_APO = APO(N, T//2, lb, ub, dim, fobj, PopPos_init2)
        
        # Chạy ARO với kết quả từ APO
        _, _, fitness_log_ARO = ARO(N, T//2, lb, ub, dim, fobj, PopPos_APO)
        
        # Kết hợp log
        fitness_log = []
        for log in fitness_log_APO:
            fitness_log.append({'Iteration': log['Iteration'], 'Best_Fitness': log['Best_Fitness']})
        for log in fitness_log_ARO:
            fitness_log.append({'Iteration': log['Iteration'] + T//2, 'Best_Fitness': log['Best_Fitness']})
        
        # Lưu kết quả
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    
    pd.concat(all_results).to_csv('PA1_apo_aro.csv', index=False)

# PA2----------------------------------------------------------------------------------
def run_aro_apo():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        lb, ub = set_bounds(idx, dim)
        fobj = lambda x: benchmark_functions(x, idx)
        
        # Chạy ARO trước
        _, PopPos_ARO, fitness_log_ARO = ARO(N, T//2, lb, ub, dim, fobj, PopPos_init3)
        
        # Chạy APO với kết quả từ ARO
        _, _, fitness_log_APO = APO(N, T//2, lb, ub, dim, fobj, PopPos_ARO)
        
        # Kết hợp log
        fitness_log = []
        for log in fitness_log_ARO:
            fitness_log.append({'Iteration': log['Iteration'], 'Best_Fitness': log['Best_Fitness']})
        for log in fitness_log_APO:
            fitness_log.append({'Iteration': log['Iteration'] + T//2, 'Best_Fitness': log['Best_Fitness']})
        
        # Lưu kết quả
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    
    pd.concat(all_results).to_csv('PA2_aro_apo.csv', index=False)

# PA3----------------------------------------------------------------------------------
def APO_ARO(N, T, lb, ub, dim, fobj, PopPos_APO):
    fitness_log = []
    global_best_fitness = float('inf')
    global_best_position = None
    
    for i in range(T):
        if i % 2 != 0:
             _, PopPos_APO, fitness_log_APO = APO(N, 1, lb, ub, dim, fobj, PopPos_APO)
        else:
            _, PopPos_APO, fitness_log_ARO = ARO(N, 1, lb, ub, dim, fobj, PopPos_APO)
            
        fitness_values = [fobj(ind) for ind in PopPos_APO]
        best_idx = np.argmin(fitness_values)
        best_fitness = fitness_values[best_idx]
        
        if best_fitness < global_best_fitness:
            global_best_fitness = best_fitness
            global_best_position = PopPos_APO[best_idx].copy()
        
        if (i) % 5 == 0:
            fitness_log.append({'Iteration': i, 'Best_Fitness': global_best_fitness})
        
    return fitness_log

#-------------------------------------------------------------------------------------
def run_apo_aro_PA3():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        lb, ub = set_bounds(idx, dim)
        fobj = lambda x: benchmark_functions(x, idx)
        fitness_log = APO_ARO(N, T, lb, ub, dim, fobj, PopPos_init4)
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    pd.concat(all_results).to_csv('PA3_apo_aro.csv', index=False)

# PA4----------------------------------------------------------------------------------
def ARO_APO(N, T, lb, ub, dim, fobj, PopPos_ARO):
    fitness_log = []
    global_best_fitness = float('inf')
    global_best_position = None
    
    for i in range(T):
        if i % 2 == 0:
             _, PopPos_ARO, fitness_log_APO = ARO(N, 1, lb, ub, dim, fobj, PopPos_ARO)
        else:
            _, PopPos_ARO, fitness_log_ARO = APO(N, 1, lb, ub, dim, fobj, PopPos_ARO)
            
        fitness_values = [fobj(ind) for ind in PopPos_ARO]
        best_idx = np.argmin(fitness_values)
        best_fitness = fitness_values[best_idx]
        
        if best_fitness < global_best_fitness:
            global_best_fitness = best_fitness
            global_best_position = PopPos_ARO[best_idx].copy()
        
        if i % 5 == 0:
            fitness_log.append({'Iteration': i, 'Best_Fitness': global_best_fitness})
        
    return fitness_log

#-------------------------------------------------------------------------------------
def run_aro_apo_PA4():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        lb, ub = set_bounds(idx, dim)
        fobj = lambda x: benchmark_functions(x, idx)
        fitness_log = ARO_APO(N, T, lb, ub, dim, fobj, PopPos_init5)
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    pd.concat(all_results).to_csv('PA4_aro_apo.csv', index=False)

# PA5----------------------------------------------------------------------------------
def APO_ARO_share(N, T, lb, ub, dim, fobj, PopPos_APO, PopPos_ARO, k=10):
    fitness_log = []
    current_iteration = 0
    
    while current_iteration < T:
        _, PopPos_APO, fitness_log_APO = APO(N, k, lb, ub, dim, fobj, PopPos_APO)
        _, PopPos_ARO, fitness_log_ARO = ARO(N, k, lb, ub, dim, fobj, PopPos_ARO)
        
        for entry in fitness_log_APO:
            entry['Iteration'] += current_iteration
        for entry in fitness_log_ARO:
            entry['Iteration'] += current_iteration
        
        fitness_log.extend(fitness_log_APO)
        fitness_log.extend(fitness_log_ARO)
        
        best_idx_APO = np.argmin([fobj(ind) for ind in PopPos_APO])
        best_idx_ARO = np.argmin([fobj(ind) for ind in PopPos_ARO])
        best_APO = PopPos_APO[best_idx_APO]
        best_ARO = PopPos_ARO[best_idx_ARO]
        
        PopPos_APO[np.random.randint(0, N)] = best_ARO
        PopPos_ARO[np.random.randint(0, N)] = best_APO
        
        current_iteration += k
    
    merged_log = {}
    for entry in fitness_log:
        it = entry['Iteration']
        if it not in merged_log or entry['Best_Fitness'] < merged_log[it]['Best_Fitness']:
            merged_log[it] = entry
    
    sorted_log = sorted(merged_log.values(), key=lambda x: x['Iteration'])
    return sorted_log

#-------------------------------------------------------------------------------------
def run_apo_aro_share():
    all_results = []
    for idx in range(6):  # Chỉ chạy 6 hàm
        lb, ub = set_bounds(idx, dim)
        fobj = lambda x: benchmark_functions(x, idx)
        fitness_log = APO_ARO_share(N, T, lb, ub, dim, fobj, PopPos_init6, PopPos_init7)
        df = pd.DataFrame(fitness_log)
        df['Function'] = benchmark_names[idx]
        all_results.append(df)
    pd.concat(all_results).to_csv('PA5_apo_aro.csv', index=False)

#-------------------------------------------------------------------------------------
if __name__ == "__main__":
    run_apo_adjusted()
    run_aro_adjusted()
    run_apo_aro() # PA1
    run_aro_apo() # PA2
    run_apo_aro_PA3() # PA3
    run_aro_apo_PA4() # PA4
    run_apo_aro_share() # PA5