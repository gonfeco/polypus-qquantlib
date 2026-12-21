# polypus_qquantlib

Port of [QQuantLib](https://github.com/NEASQC/FinancialApplications) (the quantum
library of the NEASQC *FinancialApplications* project, written for myQLM) to
[Polypus](https://github.com/Bahia-Software/polypus), a framework for distributed
quantum execution.

It keeps the modular structure and the public API of QQuantLib (same classes,
methods and attributes wherever possible), but every circuit is a `polypus.Circuit`
and is executed with Polypus instead of a myQLM QPU.

## Status

| Package | Contents | Status |
|---|---|---|
| `DL` | `data_loading` (probability and function loading), `encoding_protocols` (`Encoding` class) | Done |
| `AA` | `amplitude_amplification` (Grover-like operators, controlled Grover) | Done |
| `AE` | `MLAE`, `IQAE`, `mIQAE`, `BAYESQAE`, `CQPEAE`, `RQAE`, `mRQAE`, `sRQAE`, `eRQAE`, `MCAE` and the general `AE` class | Done |
| `PE` | `classical_qpe` (`CQPE`), `windows_pe` (cosine, sine and Kaiser windows) | Done |
| `utils` | `data_extracting` (`get_results`, `measure_hits`), `circuit_tools` (`adjoint`, `controlled`, `unitary`, `circuit_statistics`), `utils` | Done |
| `finance` | Option pricing on top of `Encoding` + `AE` | Not ported yet |

`IQPE` and `IQPEAE` (iterative phase estimation) are not ported.

Every module has been validated against the original QQuantLib (same states and
operators up to ~1e-15, including the global phase, or the same statistical
behaviour for the stochastic algorithms).

## Main differences with QQuantLib

* **Circuits**: functions and classes return `polypus.Circuit` objects. To use one
  inside a larger circuit: `circuit.compose(gate, qubits=[...])`. myQLM's `.dag()`
  and `.ctrl()` are replaced by `utils.circuit_tools.adjoint` and `controlled`.
* **Qubit order**: little-endian (Polypus convention): qubit 0 is the least
  significant bit, so element `i` of a loaded array corresponds to state `|i>`.
  `target` keeps the QQuantLib convention (binary representation, most significant
  bit first) and `index` is a list of qubit indices.
* **Execution**: instead of a myQLM `qpu`, the algorithms take `infrastructure`
  (`"local"` by default), `backend` (`"polypus"` by default) and `run_kwargs`
  (extra arguments of `polypus.run_quantum_circuit`, for example a `seed`).
* **Shots**: AE algorithms always measure with the shots that the algorithm
  requires (integer `>= 1`); there is no "exact" mode inside the algorithms.
  `get_results(..., shots=0)` still gives exact probabilities and amplitudes for
  general use.
* **Data loading**: only the multiplexor method is implemented (the `multiplexor`
  keyword is accepted and ignored).
* **Bug fixes**: several issues of the original were fixed. They are documented in
  the docstring of each module and in the notebooks.

## Installation

Python 3.10 to 3.13. From the root of this repository:

```bash
pip install -e .                 # package + dependencies (polypus-quantum, numpy, scipy, pandas)
pip install -e ".[notebooks]"    # + matplotlib and ipykernel, to run the notebooks
pip install -e ".[test]"         # + pytest
```

Polypus is published on PyPI as `polypus-quantum` and is imported as `polypus`.

## Quick example

Load $p(x)$ and $f(x)$ with the direct encoding and estimate
$\sum_x p(x) f(x)$ with RQAE (which also recovers the sign):

```python
import numpy as np
from polypus_qquantlib.DL.encoding_protocols import Encoding
from polypus_qquantlib.AE.ae_class import AE

x = np.linspace(0.5, 3.0, 2**4)
p = np.exp(-(x - 2.0) ** 2)
p = p / p.sum()
f = np.cos(x)                       # |f| <= 1, changes sign

encoding = Encoding(array_function=f, array_probability=p, encoding=2)
encoding.run()

solver = AE(
    oracle=encoding.oracle, target=encoding.target, index=encoding.index,
    ae_type="RQAE", epsilon=0.001, gamma=0.05, q=2,
    run_kwargs={"seed": 1234},
)
solver.run()
print(solver.ae_pdf * encoding.encoding_normalization)   # ae, ae_l, ae_u
print(np.sum(p * f))                                     # exact value
```

## Notebooks

`polypus_qquantlib/misc/` contains the Polypus versions of the QQuantLib notebooks,
saved with their outputs. The numbering follows the original notebooks:

| Notebook | Topic |
|---|---|
| `01_Data_Loading_Module_Use_polypus` | Data loading |
| `02_Amplitude_Amplification_Operators_polypus` | Grover-like operators |
| `03_Maximum_Likelihood_Amplitude_Estimation_Class_polypus` | MLAE |
| `04_Classical_Phase_Estimation_Class_polypus` | CQPE and CQPEAE |
| `04-02_Classical_Phase_Estimation_Windows_polypus` | Windowed CQPE |
| `06_Iterative_Quantum_Amplitude_Estimation_class_polypus` | IQAE and mIQAE |
| `07_Real_Quantum_Amplitude_Estimation_class_polypus` | RQAE |
| `07-02_Improvements_on_Real_Quantum_Amplitude_Estimation_polypus` | mRQAE, sRQAE and eRQAE |
| `08_AmplitudeEstimation_Class_polypus` | MCAE and the `AE` class |
| `09_DataEncodingClass_polypus` | `Encoding` class |
| `22_BayesianQuantumAmplitudeEstimation_polypus` | BAYESQAE |

The first cell of each notebook looks upwards for the folder that contains
`polypus_qquantlib`, so they also work without installing the package.

## Tests

```bash
python -m pytest polypus_qquantlib/tests -v
```

All the test files except `test_amplitude_amplification.py` can also be run
without pytest: `python polypus_qquantlib/tests/test_<module>.py`.

## License and credits

This work is a derivative of QQuantLib (NEASQC *FinancialApplications*), whose
original authors are Alberto Pedro Manzano Herrero and Gonzalo Ferro, and is
distributed under the same licence, the
[European Union Public Licence v. 1.2](LICENSE) (EUPL-1.2).

The algorithms are described in the references quoted in the docstring of each
module (Brassard et al., Suzuki et al., Grinko et al., Fukuzawa et al.,
Manzano et al., among others).
