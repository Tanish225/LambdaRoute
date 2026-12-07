"""
Optical physical-layer conversion utilities and modulation standards.

Provides exact conversions between linear/dB Q-factor, Bit Error Rate (BER),
and spectral-efficiency parameters for coherent WDM modulation formats.
"""
import math

BER_TARGET = 1e-3  # standard pre-FEC BER threshold

# Constellation sizes present in the BalkanCom 2022 WDM dataset
CONSTELLATIONS = {
    2:  {"name": "BPSK",  "bits_per_symbol": 1},
    4:  {"name": "QPSK",  "bits_per_symbol": 2},
    8:  {"name": "8QAM",  "bits_per_symbol": 3},
    16: {"name": "16QAM", "bits_per_symbol": 4},
    32: {"name": "32QAM", "bits_per_symbol": 5},
    64: {"name": "64QAM", "bits_per_symbol": 6},
}


def ber_from_q(q_lin: float) -> float:
    """BER for an AWGN coherent link with linear Q-factor: 0.5 * erfc(Q / sqrt(2))."""
    if q_lin <= 0:
        return 0.5
    return 0.5 * math.erfc(q_lin / math.sqrt(2.0))


def q_from_ber(ber: float) -> float:
    """Invert BER = 0.5 * erfc(Q / sqrt(2)) by bisection and return Q in dB."""
    ber = min(max(float(ber), 1e-15), 0.4999)
    lo, hi = 1e-4, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ber_from_q(mid) > ber:
            lo = mid
        else:
            hi = mid
    return 20.0 * math.log10(hi)


Q_THRESHOLD_DB = q_from_ber(BER_TARGET)  # ~9.80 dB for BER = 1e-3


def constellation_name(order: int) -> str:
    """Return human-readable modulation name (e.g. 4 -> QPSK, 16 -> 16QAM)."""
    info = CONSTELLATIONS.get(int(order))
    return info["name"] if info else f"{order}QAM"
