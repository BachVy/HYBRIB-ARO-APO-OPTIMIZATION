import pandas as pd
import matplotlib.pyplot as plt
from benchmark import benchmark_names

def visualize():
    plt.figure(figsize=(15, 9))
    
    # Đọc dữ liệu từ các file
    apo = pd.read_csv('apo.csv')
    aro = pd.read_csv('aro.csv')
    pa1 = pd.read_csv('PA1_apo_aro.csv')
    pa2 = pd.read_csv('PA2_aro_apo.csv')
    pa3 = pd.read_csv('PA3_apo_aro.csv')
    pa4 = pd.read_csv('PA4_aro_apo.csv')
    pa5 = pd.read_csv('PA5_apo_aro.csv')
    
    # Vẽ 6 đồ thị tương ứng 6 hàm
    for i, func in enumerate(benchmark_names):
        plt.subplot(2, 3, i+1)  # Sắp xếp thành 2 hàng, 3 cột
        
        # Lọc dữ liệu theo hàm
        apo_func = apo[apo['Function'] == func]
        aro_func = aro[aro['Function'] == func]
        pa1_func = pa1[pa1['Function'] == func]
        pa2_func = pa2[pa2['Function'] == func]
        pa3_func = pa3[pa3['Function'] == func]
        pa4_func = pa4[pa4['Function'] == func]
        pa5_func = pa5[pa5['Function'] == func]
        
        # Vẽ 7 đường
        plt.plot(apo_func['Iteration'], apo_func['Best_Fitness'], label='APO', color='cyan')
        plt.plot(aro_func['Iteration'], aro_func['Best_Fitness'], label='ARO', color='orange')
        plt.plot(pa1_func['Iteration'], pa1_func['Best_Fitness'], label='PA1: APO → ARO', linestyle='--', color='green')
        plt.plot(pa2_func['Iteration'], pa2_func['Best_Fitness'], label='PA2: ARO → APO', linestyle='--', color='red')
        plt.plot(pa3_func['Iteration'], pa3_func['Best_Fitness'], label='PA3: APO-ARO Alt.', linestyle='-.', color='blue')
        plt.plot(pa4_func['Iteration'], pa4_func['Best_Fitness'], label='PA4: ARO-APO Alt.', linestyle='-.', color='black')
        plt.plot(pa5_func['Iteration'], pa5_func['Best_Fitness'], label='PA5: APO-ARO Share', linestyle=':', color='brown')
        
        plt.title(func)
        plt.xlabel('Iteration')
        plt.ylabel('Best Fitness (log)')
        plt.yscale('log')
        plt.grid(True)
    
    # Đặt legend bên ngoài biểu đồ
    plt.tight_layout()
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), title="Algorithms")
    plt.savefig('comparison_all.png', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    visualize()