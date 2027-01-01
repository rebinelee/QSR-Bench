import numpy as np
from quantum import check

for n in (4, 8, 12):
    x = np.pi + np.linspace(-0.55, 0.35, n)
    check(x, x[::-1])
    check(x, x)
    print(f'{n} qubits: NumPy and Qiskit statevector checks passed')
