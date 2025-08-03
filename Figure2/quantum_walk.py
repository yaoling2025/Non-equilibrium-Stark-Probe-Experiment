# -*- coding: utf-8 -*-
"""
Created on Wed Nov  3 16:03:14 2021

@author: yhshi
"""

from functools import reduce
import matplotlib.pyplot as plt
import numpy as np
import qutip
from numpy import size
from qutip import *
import scipy
#%%

centerFreq=4.5
qubits10 = ['q' + str(idx) for idx in range(11, 21)]
N = 2

T1s9 = [21707.18573953267, 20691.57901993799, 19228.576542319992, 13613.919768409572, 31035.478226261483, 16093.80205689133, 33233.04548460277, 26704.67619449628, 30952.81011148181]  ## ns ##
T2s9 = [2122.532853090033, 1864.2212586985183, 1834.2017963863038, 2094.966204050456, 2215.040138360125, 1858.5876041743395, 1876.0666411488814, 1585.488952595711, 2072.7923045830457] ## ns ##

def a_dag(qubit_idx, num_qubits, N=2):
    ops = []
    for idx in range(1, num_qubits + 1):
        if idx != qubit_idx:
            ops.append(qeye(N))
        else:
            ops.append(create(N))
    return reduce(tensor, ops)


def a(qubit_idx, num_qubits, N=2):
    ops = []
    for idx in range(1, num_qubits + 1):
        if idx != qubit_idx:
            ops.append(qeye(N))
        else:
            ops.append(destroy(N))
    return reduce(tensor, ops)


def Number(qubit_idx, num_qubits, N=2):
    ops = []
    for idx in range(1, num_qubits + 1):
        if idx != qubit_idx:
            ops.append(qeye(N))
        else:
            ops.append(num(N))
    return reduce(tensor, ops)


def w_DDE(num_qubits, qubit_idx, deltaFreq=0.024, centerFreq=4.6,  df_type='Gaussian', sigma=None, random_h=False, doPlot=False):
    freqInfo = {}; freqlist=[]
    for idx in range(num_qubits):
        if df_type.lower() == 'linear' or 'stark':
            freq = centerFreq + deltaFreq * idx
        else:
            if sigma is None:
                sigma = 1e-100
            numerator = (idx - qubit_idx)**2
            denominator = sigma**2
            freq = centerFreq + deltaFreq * np.exp(-numerator / denominator)
            
        freqlist.append(freq)
    print(freqlist)
    if random_h:
        freqlist = [freqlisti + np.random.uniform(-0.1, 0.1)*1e-3 if idx in [3, 4, 5] else freqlisti + np.random.uniform(-0.0001, 0.0001)*1e-3 for idx, freqlisti in enumerate(freqlist) ]
        print('***************************')
        print('freqs are ', freqlist)
        print('***************************')
    if doPlot:
        plt.figure()
        plt.plot(qubits, freqlist, 'o-', markersize=7)
        plt.grid(True)
        plt.legend(loc=0) 
    return np.array(freqlist)

def H_harm(num_qubits, w, N=2):
    if np.iterable(w) is False:
        w = [w] * num_qubits
    w = np.array([w]).ravel()
    assert (isinstance(w, np.ndarray) is True)
    assert (len(w) == num_qubits)
    H = 0
    for idx in range(1, num_qubits + 1):
        H += w[idx - 1] * a_dag(idx, num_qubits, N) * a(idx, num_qubits, N)
    return H


def H_anharm(num_qubits, Ec, N=2):
    if np.iterable(Ec) is False:
        Ec = [Ec] * num_qubits
    Ec = np.array([Ec]).ravel()
    assert (isinstance(Ec, np.ndarray) is True)
    assert (len(Ec) == num_qubits)
    alpha = -Ec
    H = 0
    for idx in range(1, num_qubits + 1):
        H += alpha[idx - 1] / 2. * a_dag(idx, num_qubits, N) * a_dag(idx, num_qubits, N) * a(idx, num_qubits, N) * a(
            idx, num_qubits, N)
    return H


def H_int_NN(num_qubits, g, N=2):
    if np.iterable(g) is False:
        g = [g] * int(num_qubits - 1)
    g = np.array([g]).ravel()
    assert (isinstance(g, np.ndarray) is True)
    assert (len(g) == num_qubits - 1)
    H = 0
    for idx in range(1, num_qubits):
        H += g[idx - 1] * a_dag(idx, num_qubits, N) * a(idx + 1, num_qubits, N)
    H = H + H.dag()
    return H


def H_int_NNN(num_qubits, g, N=2):
    if num_qubits < 3:
        H = np.zeros((N ** num_qubits, N ** num_qubits))
        H = Qobj(H, dims=[[N] * num_qubits, [N] * num_qubits])
    else:
        if np.iterable(g) is False:
            g = [g] * int(num_qubits - 2)
        g = np.array([g]).ravel()
        assert (isinstance(g, np.ndarray) is True)
        assert (len(g) == num_qubits - 2)
        H = 0
        for idx in range(1, num_qubits - 1):
            H += g[idx - 1] * a_dag(idx, num_qubits, N) * a(idx + 2, num_qubits, N)
        H = H + H.dag()
    return H


def stateQ(state, N=2):
    _stateQ = [basis(N, int(state[i])) for i in range(len(state))]
    return reduce(tensor, _stateQ)
    

def H_total(num_qubits, qubit_idx, g_NNN=0, Ec=0, g_NN=-8.0, deltaFreq=-0.024, centerFreq=4.6, df_type='Gaussian', random_g=False, random_h=False, w=None, sigma=None, N=2):
    
        
    if np.iterable(g_NN) is False:
        g_NN = [g_NN] * int(num_qubits - 1)
        if random_g:
            # g_NN = [g_NNi + np.random.uniform(-0.2, 0.2) for g_NNi in g_NN]
            g_NN = [g_NNi + 0.1 if idx in [4] else g_NNi + 0.0 for idx, g_NNi in enumerate(g_NN)]
            print('***************************')
            print('gs are: ', g_NN)
            print('***************************')
    for idx, g_NNi in enumerate(g_NN):
        if np.abs(g_NNi) > 1:
            g_NN[idx] = g_NNi*1e-3
    g_NN = np.array([g_NN]).ravel()
    
    assert (len(g_NN) == num_qubits - 1)

    if w is None:
        w = w_DDE(num_qubits, qubit_idx, deltaFreq=deltaFreq, centerFreq=centerFreq, df_type=df_type, sigma=sigma, random_h=random_h, doPlot=False)
    else:
        if np.iterable(w) is False:
            w = [w] * int(num_qubits)
        w = np.array([w]).ravel()
        assert (len(w) == num_qubits)

    H = H_harm(num_qubits, w, N=N) + H_anharm(num_qubits, Ec, N=N) + H_int_NN(num_qubits, g_NN, N=N) + H_int_NNN(
        num_qubits, g_NNN, N=N)
    return H


def quantum_walk(qubits, H, psi0, times, T1=None, T2=None, N=2, returnData=False, \
                 doPlot=True, fig=None, figAx=None, cmap='inferno', interpolation='quadric', vmin=None, vmax=None, \
                 ratio=0.618, labels_size=14, ticks_size=14,figsize=(7,7),title='1000000000'):
    '''
        qubits = ['q1', 'q2', ...]
    '''

    # 比特总数
    num_qubits = len(qubits)
    assert (psi0.dims[0] == [N] * num_qubits)
    # 耗散项
    c_ops = []
    if T1 is not None:
        T1 = np.array([T1]).ravel()
        assert (len(T1) == num_qubits)
        Gamma1 = np.sqrt(1 / T1)
        for idx1 in range(1, num_qubits + 1):
            c_ops.append(Gamma1[idx1 - 1] * a(idx1, num_qubits, N))

    if T2 is not None:
        T2 = np.array([T2]).ravel()
        assert (len(T2) == num_qubits)
        Gamma2 = np.sqrt(1 / T2 / 2.)
        qeye_all = reduce(tensor, [qeye(N) for i in range(num_qubits)])
        for idx2 in range(1, num_qubits + 1):
            c_ops.append(Gamma2[idx2 - 1] * (qeye_all - 2. * Number(idx2, num_qubits, N)))
    # 粒子数期望
    e_ops = [Number(idx, num_qubits, N) for idx in range(1, num_qubits + 1)]
    # 演化
    res = mesolve(H, psi0, times, c_ops, e_ops)
    probs = np.array(res.expect)
    # 画图
    if doPlot:
        if figAx is None:
            fig = plt.figure(fig,figsize)
            ax = fig.add_subplot(111)
        else:
            ax = figAx

        qubits_index = [int(q[1:]) for q in qubits]
        xLen = max(times) * ratio / num_qubits
        ax_plot = ax.imshow(probs.T, extent=[0, xLen * len(qubits_index), min(times), max(times)],
                            origin='lower', cmap=cmap, interpolation=interpolation, vmin=vmin, vmax=vmax)
        ax.set_xticks([xLen * (idx + 0.5) for idx in range(len(qubits_index))])
        ax.set_xticklabels([str(qubits_index_i) for qubits_index_i in qubits_index], fontsize=ticks_size)
        ax.set_title(title)

        ax.tick_params(labelsize=ticks_size)

        colorbar_plot = fig.colorbar(ax_plot, ax=ax)
        colorbar_plot.ax.tick_params(labelsize=ticks_size)
        colorbar_plot.ax.set_ylabel('Prob.', fontsize=labels_size)

        ax.set_xlabel("Qubit", fontsize=labels_size)
        ax.set_ylabel("Time (us)", fontsize=labels_size)
        # plt.tight_layout()
    # 返回值
    if returnData:
        return res, probs


def run_quantum_walk(num_qubits=10, TuneQ='q12', ExciteQubits=None, g_NNN=0, Ec=0, g_NN=-8.0, deltaFreq=-0.024, centerFreq=4.5, df_type='Gaussian', w=None, sigma=None, T1=None, T2=None, tlist = np.arange(0, 501, 5), random_g=False, random_h=False, doPlot=True, cmap='BuPu', returnAll=False):
    print(num_qubits)
    if num_qubits == 10:
        qubitsAll = qubits10
    elif num_qubits == 9:
        if TuneQ == 'q12':
            qubitsAll = ['q' + str(idx) for idx in range(12, 21)]
        elif TuneQ == 'q19':
            qubitsAll = ['q' + str(idx) for idx in range(11, 20)]
        else:
            print('TuneQ is wrong!!!')
    else:
        print('Please check num_qubits again !!!')
    SATES_STR = ['0']*len(qubitsAll)    
    if ExciteQubits is not None:
        for index, qubit in enumerate(qubitsAll):
            if qubit in ExciteQubits:
                SATES_STR[index] = '1'      
    SATES_STR = [''.join(SATES_STR)]
    print ('simulated state %s', SATES_STR)    
    qubit_idx = qubitsAll.index(TuneQ)
    H = 2 * np.pi * H_total(num_qubits, qubit_idx, g_NNN=g_NNN, Ec=Ec, g_NN=g_NN, deltaFreq=deltaFreq, centerFreq=centerFreq, df_type=df_type, w=w, sigma=sigma, N=N, random_g=random_g, random_h=random_h)

    for ii, state in enumerate(SATES_STR):
        psi0 = stateQ(state)
        res, probs = quantum_walk(qubitsAll, H, psi0, tlist, T1=T1, T2=T2, returnData=True, doPlot=doPlot, fig=None, figAx=None, cmap=cmap, interpolation=None, vmin=None, vmax=None, ratio=0.618, labels_size=14, ticks_size=14,title=f'state: |{state}> Type: {df_type} dh: {deltaFreq} GHz')
    if returnAll == True:
        return res, probs
    else:
        return probs