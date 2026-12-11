"""
TensorCircuit-NG is a Python framework for quantum computing and simulation.

Citation
If you use TensorCircuit or TensorCircuit-NG in research, please cite both
software papers:

- Shi-Xin Zhang et al., "TensorCircuit: a Quantum Software Framework for the
  NISQ Era," Quantum 7, 912 (2023), doi:10.22331/q-2023-02-02-912.
- Shi-Xin Zhang et al., "TensorCircuit-NG: A Universal, Composable, and
  Scalable Platform for Quantum Computing and Quantum Simulation,"
  Quantum Sci. Technol. 11, 0450h4 (2026), doi:10.1088/2058-9565/aec6d4.

Use ``tensorcircuit.cite()`` for BibTeX or APS-formatted references.
"""

__version__ = "1.11.0"
__author__ = "TensorCircuit-NG Authors"
__creator__ = "refraction-ray"

import importlib
from typing import Any, List
from .utils import gpu_memory_share

gpu_memory_share()

# ``cite`` must be bound before any submodule imports tensornetwork:
# tensornetwork-ng treats a ``tensorcircuit`` module without ``cite`` as the
# legacy TensorCircuit package and warns users to upgrade.
from .about import about, cite
from .cons import (
    backend,
    set_backend,
    set_dtype,
    set_contractor,
    get_backend,
    get_dtype,
    get_contractor,
    set_function_backend,
    set_function_dtype,
    set_function_contractor,
    runtime_backend,
    runtime_dtype,
    runtime_contractor,
)  # prerun of set hooks
from . import gates
from . import quditgates
from . import basecircuit
from .gates import Gate
from .quditcircuit import QuditCircuit
from .analogcircuit import AnalogCircuit
from .circuit import Circuit, expectation
from .u1circuit import U1Circuit

try:
    from .symbolcircuit import SymbolCircuit
except (ImportError, ModuleNotFoundError):
    pass

from .mpscircuit import MPSCircuit
from .densitymatrix import DMCircuit as DMCircuit_reference
from .densitymatrix import DMCircuit2

DMCircuit = DMCircuit2  # compatibility issue to still expose DMCircuit2
DensityMatrixCircuit = DMCircuit

try:
    from .stabilizercircuit import StabilizerCircuit

    CliffordCircuit = StabilizerCircuit
    StabCircuit = StabilizerCircuit
except (ImportError, ModuleNotFoundError):
    pass

from .gates import num_to_tensor, array_to_tensor
from .vis import qir2tex, render_pdf
from . import interfaces
from . import templates
from . import results
from . import quantum
from .quantum import (
    LinearOperator,
    QuOperator,
    QuVector,
    QuAdjointVector,
    QuScalar,
    aslinearoperator,
)
from . import matrixfunc
from . import spectral
from . import compiler
from . import cloud
from . import fgs
from .fgs import FGSSimulator
from . import pauliprop
from .pauliprop import pauli_propagation
from . import timeevol

FGSCircuit = FGSSimulator

# lazy imports for heavy frameworks
# name: (module_relative_path, is_module)
_lazy_imports = {
    "tnalg": (".tnalg", True),
    "keras": (".keras", True),
    "KerasLayer": (".keras", False),
    "KerasHardwareLayer": (".keras", False),
    "torchnn": (".torchnn", True),
    "TorchLayer": (".torchnn", False),
    "TorchHardwareLayer": (".torchnn", False),
}


def __getattr__(name: str) -> Any:
    if name in _lazy_imports:
        path, is_module = _lazy_imports[name]
        module = importlib.import_module(path, __package__)
        if is_module:
            attr = module
        else:
            attr = getattr(module, name)
        globals()[name] = attr
        return attr
    raise AttributeError("module %s has no attribute %s" % (__name__, name))


def __dir__() -> List[str]:
    return sorted(set(globals().keys()).union(_lazy_imports.keys()))


try:
    from qiskit import QuantumCircuit

    QuantumCircuit.cnot = QuantumCircuit.cx
    QuantumCircuit.toffoli = QuantumCircuit.ccx
    QuantumCircuit.fredkin = QuantumCircuit.cswap

    # amazing qiskit 1.0 nonsense...
except (ModuleNotFoundError, ImportError):
    pass

# just for fun
from .asciiart import set_ascii
