from functools import reduce
import numpy as np
from qutip import *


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


def H_harm(num_qubits, w, N=2):
    if not np.iterable(w):
        w = [w] * num_qubits
    w = np.array([w]).ravel()
    assert isinstance(w, np.ndarray)
    assert len(w) == num_qubits

    H = 0
    for idx in range(1, num_qubits + 1):
        H += w[idx - 1] * a_dag(idx, num_qubits, N) * a(idx, num_qubits, N)
    return H


def H_anharm(num_qubits, Ec, N=2):
    if not np.iterable(Ec):
        Ec = [Ec] * num_qubits
    Ec = np.array([Ec]).ravel()
    assert isinstance(Ec, np.ndarray)
    assert len(Ec) == num_qubits

    alpha = -Ec
    H = 0
    for idx in range(1, num_qubits + 1):
        H += alpha[idx - 1] / 2. * a_dag(idx, num_qubits, N) * a_dag(idx, num_qubits, N) * a(idx, num_qubits, N) * a(
            idx, num_qubits, N)
    return H


def H_int_NN(num_qubits, g, N=2):
    if not np.iterable(g):
        g = [g] * (num_qubits - 1)
    g = np.array([g]).ravel()
    assert isinstance(g, np.ndarray)
    assert len(g) == num_qubits - 1

    H = 0
    for idx in range(1, num_qubits):
        H += g[idx - 1] * a_dag(idx, num_qubits, N) * a(idx + 1, num_qubits, N)
    H = H + H.dag()
    return H


def w_DDE(num_qubits, deltaFreq=0.024, centerFreq=4.6, df_type='linear'):
    freqlist = []
    for idx in range(num_qubits):
        if df_type.lower() in ['linear', 'stark']:
            freq = centerFreq + deltaFreq * idx
        freqlist.append(freq)
    return np.array(freqlist)


def H_total(num_qubits, Ec=0, g_NN=-8.0, deltaFreq=-0.024,
            centerFreq=4.6, df_type='linear', N=2):
    w = w_DDE(num_qubits, deltaFreq=deltaFreq, centerFreq=centerFreq, df_type=df_type)

    if not np.iterable(g_NN):
        g_NN = [g_NN] * (num_qubits - 1)

    for idx, g_NNi in enumerate(g_NN):
        if np.abs(g_NNi) > 1:
            g_NN[idx] = g_NNi * 1e-3
    g_NN = np.array([g_NN]).ravel()
    assert len(g_NN) == num_qubits - 1

    H = (H_harm(num_qubits, w, N=N) +
         H_anharm(num_qubits, Ec, N=N) +
         H_int_NN(num_qubits, g_NN, N=N))

    return H


def quantum_walk(H, psi0, times, num_qubits, N=2):
    e_ops = [Number(idx, num_qubits, N) for idx in range(1, num_qubits + 1)]
    res = mesolve(H, psi0, times, [], e_ops, options=Options(nsteps=1000000))
    probs = np.array(res.expect)
    return res, probs


def run_quantum_walk(num_qubits=9, Ec=0, g_NN=-8.0, deltaFreq=-0.024,
                     centerFreq=4.5, tlist=np.arange(0, 151, 5)):
    H = 2 * np.pi * H_total(num_qubits, Ec=Ec, g_NN=g_NN,
                            deltaFreq=deltaFreq, centerFreq=centerFreq)

    state = '000010000'
    psi0 = tensor([basis(2, int(state[i])) for i in range(num_qubits)])
    e_ops = [Number(idx, num_qubits, 2) for idx in range(1, num_qubits + 1)]
    res = mesolve(H, psi0, tlist, [], e_ops, options=Options(nsteps=1000000))
    probs = np.array(res.expect)
    return probs
