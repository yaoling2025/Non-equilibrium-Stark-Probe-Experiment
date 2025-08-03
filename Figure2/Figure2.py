import qutip as qt
from qutip import *
import numpy as np
import scipy
import scipy.io
import matplotlib as mpl
from matplotlib import pylab as plt
import matplotlib.colors as colors
import matplotlib.ticker as ticker
from matplotlib.ticker import ScalarFormatter

import math
import re
import os
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
mpl.rcParams['savefig.transparent'] = False

import quantum_walk as qw

path, fileName = os.path.split(os.path.abspath(__file__))
parent_dir = os.path.dirname(path)
path = path + '\\'
parent_dir = parent_dir + '\\'

num_qubits = 9
centerFreq = 4.5

T1s = [T1i*1000 for T1i in [16.05, 22.90, 13.661, 19.387, 33.135, 26.843, 32.875, 26.793, 34.169]]
T2s = [T2i*5000 for T2i in [2.056, 1.557, 1.995, 2.136, 2.159, 1.520, 1.918, 1.534, 2.098]]

#%% Get Probability

def get_probability_QWs_Expe(hs=[-0.0, -0.008, -0.015], rep=10):
    probs = {}
    for h in hs:
        ExpData = scipy.io.loadmat(parent_dir + f'ExperimentData_Figshare\\Fig2\\Quantum Walks\\h{np.round(h*1000, 3)} MHz.mat')

        t = ExpData['t'].flatten()
        tlists = np.arange(0, 351, 10)
        choose_index = []
        for ti in tlists:
            idx = np.argmin(np.abs(t-ti))
            choose_index.append(idx)
        probs[h] = np.mean(ExpData['prob'][0:rep], axis=0)[choose_index]
    return probs, tlists

def get_probability_QWs_Simu(ExciteQubits=['q16'], num_qubits=9, hs=[-0.0, -0.008, -0.015], J=-8.0, delay=None, T1=None, T2=None):
    if np.abs(J)<1.0:
        J = J*1e3
    probs = {}
    for h in hs:
        probs[h] = qw.run_quantum_walk(num_qubits=num_qubits, TuneQ='q12', ExciteQubits=ExciteQubits, g_NNN=0, Ec=0, g_NN=J, deltaFreq=h, df_type='stark', w=None, sigma=None, T1=T1, T2=T2, tlist=delay, doPlot=False, random_g=False, random_h=False)
    return probs
    
def get_probability_cfi(Excited_Qubits, h, index=[1]):
    """Load and process probability data from mat file."""
    file_path = parent_dir + f'ExperimentData_Figshare\\Fig2\\Classical Fisher Information\\h{math.floor(np.round(h*1000, 3))}_CFI\\h{np.round(h*1000, 3)} MHz.mat'
    
    mat_data = scipy.io.loadmat(file_path)
    probs_exp_ori = np.array(mat_data['prob'])
    probs_len = probs_exp_ori.shape[0]
    
    for idx in index:
        if idx not in range(probs_len):
            print('Wrong!!! The index is overflow!!!')
    probs_exp = probs_exp_ori[index]

    num_qubits = len(mat_data['prob'][0,0,:])
    tlist = np.array(mat_data['t'].flatten())
    g = mat_data['J'].flatten()[0]
    return probs_exp, num_qubits, tlist, g

def calculate_CFI_func_2points(likelihood, likelihood_p, epsilon):
    score = (likelihood_p - likelihood) / epsilon
    fisher_info = np.zeros(len(likelihood))

    for i in range(len(likelihood)):
        mask = likelihood[i] >0
        fisher_info[i] = np.sum((score[i][mask] ** 2) / likelihood[i][mask])

    return fisher_info

def calculate_CFI_func_5points(likelihood, likelihood_p, likelihood_p2, likelihood_m, likelihood_m2, epsilon):
    score = (-likelihood_p2 + 8 * likelihood_p - 8 * likelihood_m + likelihood_m2) / (12 * epsilon)
    fisher_info = np.zeros(len(likelihood))

    for i in range(len(likelihood)):
        mask = likelihood[i] >0
        fisher_info[i] = np.sum((score[i][mask] ** 2) / likelihood[i][mask])

    return fisher_info

#%% Fisher Informtion

def evolve_state(field_strength=-0.02, J=-0.008):
    initial_state_index = 4
    num_time_steps = 71
    simulation_time = 350
    N = 9
    initial_state = qt.basis(N, initial_state_index)
    times = np.linspace(0, simulation_time, num_time_steps)
    
    basis_states = [qt.basis(N, i) for i in range(N)]
    coupling = sum(basis_states[i] * basis_states[i + 1].dag() for i in range(N - 1))
    coupling_term = 2 * np.pi * J * (coupling + coupling.dag())
    stark_term = sum(i * state * state.dag() for i, state in enumerate(basis_states))
    H = coupling_term + field_strength * stark_term * (-2 * np.pi)

    result = qt.mesolve(H, initial_state, times, options=qt.Options(nsteps=1000000))
    return times, result.states

def calculate_QFI_with_pure_state_formula(h_freq=-0.02, epsilon_factor=1e6, J=-0.008):
    if np.abs(J) > 1:
        J = J*1e-3
    
    epsilon = abs(h_freq) / epsilon_factor

    _, states_plus = evolve_state(h_freq + epsilon, J=J)
    _, states_minus = evolve_state(h_freq - epsilon, J=J)
    _, states = evolve_state(h_freq, J=J)

    qfi_values = np.zeros(len(states))

    for idx in range(len(states_plus)):
        partial_state = (states_plus[idx] - states_minus[idx]) / (2 * epsilon)
        qfi_values[idx] = np.real(
            4 * (partial_state.dag() * partial_state - abs(partial_state.dag() * states[idx]) ** 2))

    return qfi_values


def Cal_CFI(Excited_Qubits=['q16'], h=-0.03, epsilons=[0.0002, 0.0002], T1T2=False, remove_index=None, index=range(30), seed=4, stats=5000):
    '''
    index: Which data are used to calculate the Fisher information
    seed: How many groups are these data divided into
    '''
    
    rep = len(index)
    assert rep>seed & rep%seed == 0
    drep = int(rep/seed)
    
    
    hs_exp = np.round([h+epsilons[0], h], 5)
    hs_simu = np.round([h+2*epsilons[1], h+epsilons[1], h, h-epsilons[1], h-2*epsilons[1]], 5)
    
    probs_exps = []
    probs_simus_withoutT1T2 = []
    probs_simus_withT1T2 = []
    
    for idx, h_exp in enumerate(hs_exp):
        probs_exp_ori, num_qubits, tlist, g = get_probability_cfi(Excited_Qubits, h_exp, index=index)
        
        probs_exp_restructed = []
        for i in range(seed): 
            probs_expi = np.mean(probs_exp_ori[i:rep:drep], axis=0)
            probs_exp_restructed.append(probs_expi)
        probs_exp_restructed = np.array(probs_exp_restructed)
        probs_exps.append(probs_exp_restructed)
    probs_exps = np.array(probs_exps) ## (hs, seed, time_point, num_qubits)
    
    for idx, h_simu in enumerate(hs_simu):
        probs_simu = qw.run_quantum_walk(num_qubits, TuneQ='q12', ExciteQubits=Excited_Qubits, g_NNN=0, Ec=0, g_NN=g, deltaFreq=h_simu, centerFreq=centerFreq, df_type='stark', w=None, sigma=None, T1=None, T2=None, tlist=tlist, doPlot=False)
        
        probs_simus_withoutT1T2.append(probs_simu)
    probs_simus_withoutT1T2 = np.array(probs_simus_withoutT1T2)
    probs_simus_withoutT1T2 = np.transpose(probs_simus_withoutT1T2, [0,2,1]) ## (hs, time_point, num_qubits)
    
    if T1T2 == True:
        for idx, h_simu in enumerate(hs_simu):
            probs_simu = qw.run_quantum_walk(num_qubits, TuneQ='q12', ExciteQubits=Excited_Qubits, g_NNN=0, Ec=0, g_NN=g, deltaFreq=h_simu, centerFreq=centerFreq, df_type='stark', w=None, sigma=None, T1=T1s, T2=T2s, tlist=tlist, doPlot=False)
            
            probs_simus_withT1T2.append(probs_simu)
        probs_simus_withT1T2 = np.array(probs_simus_withT1T2)
        probs_simus_withT1T2 = np.transpose(probs_simus_withT1T2, [0,2,1]) ## (hs, time_point, num_qubits)
    
    
    FI_expe = []
    for i in range(seed):
        FI_expei = calculate_CFI_func_2points(probs_exps[0, i], probs_exps[1, i], epsilons[0])          
        FI_expe.append(FI_expei)
    FI_expe = np.array(FI_expe)
    FI_expe_mean = np.mean(FI_expe, axis=0)
    FI_expe_std = np.std(FI_expe, axis=0)/math.sqrt(1)
    FI_simu_withoutT1T2 = calculate_CFI_func_5points(probs_simus_withoutT1T2[2], probs_simus_withoutT1T2[3], probs_simus_withoutT1T2[4], probs_simus_withoutT1T2[1], probs_simus_withoutT1T2[0], epsilons[1])
    
    if T1T2 == True:
        FI_simu_withT1T2 = calculate_CFI_func_5points(probs_simus_withT1T2[2], probs_simus_withT1T2[3], probs_simus_withT1T2[4], probs_simus_withT1T2[1], probs_simus_withT1T2[0], epsilons[1])
    ################################################
    
    t_simu, t_exp = tlist, tlist
    
    if remove_index is not None:
        aa = list(range(len(tlist)))
        for ii in remove_index:
            aa.remove(ii)
        t_exp = t_exp[aa]
        FI_expe_mean = FI_expe_mean[aa]
        FI_expe_std = FI_expe_std[aa]
    
    if T1T2 == True:
        return t_exp, t_simu, FI_expe_mean, FI_expe_std, FI_simu_withoutT1T2, FI_simu_withT1T2, FI_expe, g
    else:
        return t_exp, t_simu, FI_expe_mean, FI_expe_std, FI_simu_withoutT1T2, FI_expe, g
            
#%%  Quantum Walk and Fisher Information 

def GetData(ExciteQubits=['q16'], hs=[0.0, -0.008, -0.015], J=-8.0, remove_indexs=[None, None], choose_indexs=[range(220), range(220)], seed=5, epsilons=[0.0001, 0.0001], joint=False, T1T2_CFI=True, T1_QWs=None, T2_QWs=None):
    probs_expe_QWs, tlists = get_probability_QWs_Expe(hs=hs)
    probs_simu_QWs = get_probability_QWs_Simu(ExciteQubits=ExciteQubits, num_qubits=num_qubits, hs=hs, J=J, delay=tlists, T1=T1_QWs, T2=T2_QWs)
    
    
    t_exp, t_simu, CFI_expe_means, CFI_expe_stds, CFI_simus_withoutT1T2, CFI_simus_withT1T2, qfi = {}, {}, {}, {}, {}, {}, {}
    for hi in hs:
        print(f'Now h is {hi}')
        i = hs.index(hi)
        if T1T2_CFI == True:
            t_exp[hi], t_simu[hi], CFI_expe_means[hi], CFI_expe_stds[hi], CFI_simus_withoutT1T2[hi], CFI_simus_withT1T2[hi], _, g = Cal_CFI(Excited_Qubits=ExciteQubits, h=hi, epsilons=epsilons, T1T2=T1T2_CFI, remove_index=remove_indexs[i], index=choose_indexs[i], seed=seed, stats=5000)
        else:
            t_exp[hi], t_simu[hi], CFI_expe_means[hi], CFI_expe_stds[hi], CFI_simus_withoutT1T2[hi], _, g = Cal_CFI(Excited_Qubits=ExciteQubits, h=hi, epsilons=epsilons, T1T2=T1T2_CFI, remove_index=remove_indexs[i], index=choose_indexs[i], seed=seed, stats=5000)
        
        qfi[hi] = calculate_QFI_with_pure_state_formula(h_freq=hi, epsilon_factor=1e6, J=g)
    
    for h in hs:
        print(h)
        scipy.io.savemat(path + f'\\Figure2data_{h*1000}.mat', {"probs_expe_QWs":probs_expe_QWs[h], "probs_simu_QWs":probs_simu_QWs[h], "tlists":tlists, "num_qubits":num_qubits, "t_exp":t_exp[h], "t_simu":t_simu[h], "CFI_expe_means":CFI_expe_means[h],  "CFI_expe_stds":CFI_expe_stds[h], "CFI_simus_withT1T2":CFI_simus_withT1T2[h], "CFI_simus_withoutT1T2":CFI_simus_withoutT1T2[h],  "qfi":qfi[h]})
        
        
def plotQWsandCFI_v1(ExciteQubits=['q16'], hs=[0.0, -0.008, -0.015], J=-8.0, T1T2_CFI=True, cmap='jet', sizes={'titlesize':18, 'ticksize':14, 'labelsize':12, 'textsize':14, 'colorbar_fontsize':14, 'colorbar_tickize':12}, fontfamily='Arial', saveFig=False, saveDir='Figure3', figsize=(16, 8), alpha=None):
    result0 = scipy.io.loadmat(path + f'\\Figure2data_-3.0.mat')
    result1 = scipy.io.loadmat(path + f'\\Figure2data_-6.0.mat')
    result2 = scipy.io.loadmat(path + f'\\Figure2data_-20.0.mat')
    result = {-0.003:result0, -0.006:result1, -0.02:result2}
    
    probs_expe_QWs, probs_simu_QWs = {}, {}
    t_exp, t_simu = {}, {}
    CFI_expe_means, CFI_expe_stds, CFI_simus_withoutT1T2, CFI_simus_withT1T2 = {}, {}, {}, {}
    qfi = {}
    for h in hs:
        probs_expe_QWs[h] = result[h]['probs_expe_QWs']
        probs_simu_QWs[h] = result[h]['probs_simu_QWs']
        t_exp[h] = result[h]['t_exp']
        t_simu[h] = result[h]['t_simu']
        CFI_expe_means[h] = result[h]['CFI_expe_means']
        CFI_expe_stds[h] = result[h]['CFI_expe_stds']
        CFI_simus_withoutT1T2[h] = result[h]['CFI_simus_withoutT1T2']
        CFI_simus_withT1T2[h] = result[h]['CFI_simus_withT1T2']
        qfi[h] = result[h]['qfi']
    tlists = result0['tlists']
    num_qubits = result0['num_qubits']
    

    fig, ax = plt.subplots(3, len(hs), num=None, squeeze=False, sharex=True, sharey=False, figsize=figsize)
    letters_exp = ['a', 'b', 'c']
    letters_simu = ['d', 'e', 'f']
    letters_CFI = ['g', 'h', 'i']
    for h in hs:
        idx = hs.index(h)
        sc = ax[0][idx].imshow(probs_expe_QWs[h].T, extent=[np.min(tlists), np.max(tlists), 0, num_qubits], origin='lower', cmap=cmap, interpolation='nearest', aspect='auto')
        sc1 = ax[1][idx].imshow(probs_simu_QWs[h], extent=[np.min(tlists), np.max(tlists), 0, num_qubits], origin='lower', cmap=cmap, interpolation='nearest', aspect='auto')
        
        ax[2][idx].plot(t_simu[h][0], CFI_simus_withoutT1T2[h][0], '-', color='#293890', linewidth=1.5, alpha=0.8, label=f'CFI Simu. no decoherence')
        if T1T2_CFI == True:
            ax[2][idx].plot(t_simu[h][0], CFI_simus_withT1T2[h][0], '-', color='#BD9AAD', linewidth=1.5, alpha=0.8, label=f'CFI Simu. with decoherence')
            
        ax[2][idx].plot(t_simu[h][0], qfi[h][0], '--', color='#BF1D2D', linewidth=1.5, alpha=alpha, label=f'QFI Simu.')
        ax[2][idx].errorbar(t_exp[h][0][1:], CFI_expe_means[h][0][1:], yerr=CFI_expe_stds[h][0][1:], fmt='o', mfc='none', color='#293890', ecolor='#293890', elinewidth=1.0, linewidth=1.0, capsize=2, alpha=alpha, markersize=6, markevery=3, errorevery=3, label=f'CFI Exp.')
        ax[2][idx].legend(fontsize=10, framealpha=0.9)
        
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 3))
        ax[2][idx].yaxis.set_major_formatter(formatter)
        ax[2][1].yaxis.set_major_locator(ticker.MultipleLocator(1e7))

        if idx == 0:
            ax[0][idx].text(0.02, 1.055, 'Exp.', ha='left', va='center', transform=ax[0][idx].transAxes, fontdict=dict(fontsize=sizes['textsize'], color='k', style='normal', family='sans-serif', weight='normal'), bbox=dict(facecolor='white', alpha=0.)) 
            
            ax[1][idx].text(0.02, 1.055, 'Simu.', ha='left', va='center', transform=ax[1][idx].transAxes, fontdict=dict(fontsize=sizes['textsize'], color='k', style='normal', family='sans-serif', weight='normal'), bbox=dict(facecolor='white', alpha=0.))

        for i in range(3):
            ax[i][idx].set_xticks(list(np.arange(0, 351, 50))) 
            ax[i][idx].set_xticklabels(list(np.round(np.arange(0, 351, 50), 3)), fontsize=sizes['ticksize'], fontfamily=fontfamily)
            ax[i][idx].tick_params(axis='both', direction='in')
        
        for i in range(2):
            ax[i][idx].set_yticks([(idx + 0.5) for idx in range(0, 9, 2)]) 
            ax[i][idx].set_yticklabels(range(1, 10, 2), fontsize=sizes['ticksize'], fontfamily=fontfamily)
            ax[i][0].set_ylabel(f'Qubit number, ' + r'$j$', size=sizes['labelsize'], fontfamily=fontfamily) 
        ax[2][idx].set_xlabel(f'Time, ' + r'$t$' + ' (ns)', size=sizes['labelsize'], fontfamily=fontfamily)
        ax[2][0].set_ylabel(f'FI', size=sizes['labelsize'], fontfamily=fontfamily) 

        ax[0][idx].set_title(r'$h = $' + r'$-$' +  f'{np.abs(h*1e3)}' + ' MHz', size=sizes['titlesize'])      
            

    plt.rcParams["mathtext.fontset"] = 'cm'
    a = fig.colorbar(sc1, ax=(ax[0][0], ax[1][0], ax[0][1], ax[1][1], ax[0][2], ax[1][2]), orientation='horizontal', fraction=0.03, pad=0.08, location='top');
    a_ax = a.ax       
    a_ax.tick_params(labelsize=sizes['colorbar_tickize']) 
    a_ax.text(1.12, 0.25, r'$P_j (t)$', ha='center', va='center', fontsize=sizes['colorbar_fontsize'], weight='heavy', transform=a_ax.transAxes)
    
    for idx in range(len(hs)):
        if idx == 0:
            x = -0.2
            y = 1.1
        else:
            x = -0.12
            y = 1.1
        ax[0][idx].text(x, y, letters_exp[idx], transform=ax[0][idx].transAxes, fontsize=18, fontweight='bold', va='top')
        
        ax[1][idx].text(x, y, letters_simu[idx], transform=ax[1][idx].transAxes, fontsize=18, fontweight='bold', va='top')
        
        ax[2][idx].text(x, y, letters_CFI[idx], transform=ax[2][idx].transAxes, fontsize=18, fontweight='bold', va='top')
        
    if saveFig == True:
        plt.savefig(path + f'\\Figure2.pdf', dpi=600)
        plt.savefig(path + f'\\Figure2.png', dpi=600)
        plt.savefig(path + f'\\Figure2.svg', dpi=600)    

#%%
if __name__ == '__main__': 
    Excited_Qubits = ['q16']    
    hs = [-0.003, -0.006, -0.020]

    
    choose_indexs = [list(range(50))]*10
    remove_indexs = [None]*10
    seed = 25
    epsilons = [0.0001, 0.0001]
    colors_list = ['#ffffff', '#07689f', '#293890']   
    n_bins = 100
    cmap = colors.LinearSegmentedColormap.from_list('How2matplotlib.com_custom_cmap', colors_list, N=n_bins)
    
    # GetData(ExciteQubits=Excited_Qubits, hs=hs, J=-8.0, remove_indexs=remove_indexs, epsilons = epsilons, choose_indexs=choose_indexs, seed=seed, T1T2_CFI=True, T1_QWs=None, T2_QWs=None)
    
    plotQWsandCFI_v1(ExciteQubits=Excited_Qubits, hs=hs, J=-8.0, T1T2_CFI=True, cmap=cmap, sizes={'titlesize':18, 'ticksize':12, 'labelsize':14, 'textsize':18, 'colorbar_fontsize':18, 'colorbar_tickize':14}, fontfamily='Arial', saveFig=True, saveDir='Figure2', figsize=(16, 12), alpha=1.0)
    







        
