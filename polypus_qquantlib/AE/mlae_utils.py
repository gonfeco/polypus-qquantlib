"""
Funciones de verosimilitud que usa la clase ``MLAE``.

Copia de ``QQuantLib/AE/mlae_utils.py``: es numpy puro, no depende del
simulador. Solo cambian los docstrings, que tenían erratas.

Si se mide :math:`\\mathcal{G}^{m_k}\\mathcal{O}|0\\rangle` :math:`n_k` veces y
:math:`h_k` de ellas sale el estado objetivo, la probabilidad de acierto es
:math:`\\sin^2((2m_k+1)\\theta)`, con :math:`a = \\sin^2\\theta`.
"""

import numpy as np

__all__ = ["likelihood", "log_likelihood", "cost_function"]


def likelihood(theta: float, m_k: int, n_k: int, h_k: int) -> float:
    r"""Verosimilitud de :math:`h_k` aciertos en :math:`n_k` medidas (Suzuki).

    .. math::
        l_k(\theta|h_k) = \sin^2\left((2m_k+1)\theta\right)^{h_k}
        \cos^2\left((2m_k+1)\theta\right)^{n_k-h_k}

    Parameters
    ----------
    theta : float
        Ángulo (radianes) con :math:`a = \sin^2\theta`.
    m_k : int
        Número de aplicaciones del operador de Grover.
    n_k : int
        Número de medidas para ese ``m_k``.
    h_k : int
        Número de aciertos (estado objetivo) en esas medidas.

    Returns
    -------
    float
        :math:`l_k(\theta|h_k)` (la verosimilitud, no su opuesto).
    """
    theta_ = (2 * m_k + 1) * theta
    p_0 = np.sin(theta_) ** 2
    p_1 = np.cos(theta_) ** 2
    return (p_0**h_k) * (p_1 ** (n_k - h_k))


def log_likelihood(theta: float, m_k: int, n_k: int, h_k: int) -> float:
    r"""Logaritmo de :func:`likelihood`.

    .. math::
        \log l_k(\theta|h_k) = 2h_k\log\left|\sin\left((2m_k+1)\theta\right)\right|
        + 2(n_k-h_k)\log\left|\cos\left((2m_k+1)\theta\right)\right|

    Los parámetros son los de :func:`likelihood`. Si el seno o el coseno se
    anulan devuelve ``-inf`` (con aviso de numpy).
    """
    theta_ = (2 * m_k + 1) * theta
    p_0 = np.sin(theta_) ** 2
    p_1 = np.cos(theta_) ** 2
    return h_k * np.log(p_0) + (n_k - h_k) * np.log(p_1)


def cost_function(angle: float, m_k: list, n_k: list, h_k: list) -> float:
    r"""Opuesto de la log-verosimilitud total del schedule (lo que se minimiza).

    .. math::
        L(\theta,\mathbf{h}) = -\sum_{k = 0}^M\log{l_k(\theta|h_k)}

    Parameters
    ----------
    angle : float
        Ángulo (radianes) con :math:`a = \sin^2\theta`.
    m_k, n_k, h_k : list
        Aplicaciones de Grover, medidas y aciertos de cada paso del schedule.

    Returns
    -------
    float
        :math:`L(\theta,\mathbf{h})`.
    """
    log_cost = 0
    for i, _ in enumerate(m_k):
        log_cost = log_cost + log_likelihood(angle, m_k[i], n_k[i], h_k[i])
    return -log_cost
