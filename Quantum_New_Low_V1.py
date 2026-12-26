# Quantum_New_Low 



# ======================================================================
# Quantum_New_Low_V1.py
# ======================================================================
#
# Quantum New Low V1
#
# Multi-Scale New Low Detection
# First Low | Extended Decline | Recovery
# Adaptive Quantum Reaction Memory
# Qiskit 4-Qubit Scale Interference
# Qiskit 5-Qubit Collective Pattern Memory
# Exact Joint Distribution
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL = math.comb(N, K)

WINDOWS = (5, 10, 20, 50, 100)

SCALES = len(WINDOWS)

PATTERN_COUNT = 1 << SCALES

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

BATCH_SIZE = 256

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# STANJA DINAMIKE
# ======================================================================

NORMAL = 0
FIRST_LOW = 1
EXTENDED_LOW = 2
RECOVERY = 3

STATE_COUNT = 4


# ======================================================================
# PARAMETRI
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    memory_scale: float

    phase: float

    local_strength: float

    collective_angle: float

    collective_strength: float


PARAMETERS = (

    Parameters(
        12.0,
        0.30,
        0.12,
        0.35,
        0.15
    ),

    Parameters(
        24.0,
        0.55,
        0.18,
        0.55,
        0.25
    ),

    Parameters(
        48.0,
        0.80,
        0.25,
        0.75,
        0.35
    ),

    Parameters(
        96.0,
        1.05,
        0.35,
        0.95,
        0.45
    ),

    Parameters(
        24.0,
        1.30,
        0.15,
        1.15,
        0.20
    ),

    Parameters(
        64.0,
        1.60,
        0.25,
        1.35,
        0.30
    ),

)


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    numbers = tuple(
        sorted(int(x) for x in numbers)
    )

    if not numbers:
        return 0

    result = 1
    current = 1

    for a, b in zip(
        numbers,
        numbers[1:]
    ):

        if b == a + 1:
            current += 1
        else:
            current = 1

        result = max(
            result,
            current
        )

    return result


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenog intervala."
    )

    return value


# ======================================================================
# CSV BEZ HEDERA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 200,
        f"{path.name}: nedovoljno kola za pet vremenskih skala."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(draws, n):

    matrix = np.zeros(
        (len(draws), n),
        dtype=np.int8
    )

    matrix[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    require(
        np.all(
            matrix.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna matrica istorijskih kola."
    )

    return matrix


# ======================================================================
# KUMULATIVNO ODSTUPANJE
# ======================================================================
#
# Za svaki broj i:
#
# D_i(t) = N * broj_pojavljivanja_i(t) - K*t
#
# Pri pojavljivanju:
#
# D_i(t+1) = D_i(t) + N-K
#
# Pri odsustvu:
#
# D_i(t+1) = D_i(t) - K
#
# Za Loto 7/39 koraci su +32 i -7.
#
# Ovo je celobrojna putanja odstupanja.
# Ne predstavlja zavrsnu raspodelu.
#
# ======================================================================

def cumulative_deviation(
    incidence,
    k
):

    count, n = incidence.shape

    increments = (
        n * incidence.astype(np.int64)
        - k
    )

    result = np.zeros(
        (count + 1, n),
        dtype=np.int64
    )

    result[1:] = np.cumsum(
        increments,
        axis=0,
        dtype=np.int64
    )

    require(
        np.all(
            result.sum(axis=1) == 0
        ),
        "Kumulativna odstupanja nisu centrirana."
    )

    return result


# ======================================================================
# NEW LOW DETECTION
# ======================================================================
#
# Novi minimum na skali w:
#
# D_i(t) < min(D_i(t-w), ..., D_i(t-1))
#
# Tekuce stanje se ne ukljucuje u prethodni
# minimum.
#
# Za pocetak istorije koristi se raspolozivi
# deo prethodnih kola.
#
# ======================================================================

def rolling_previous_minimum(
    values,
    window
):

    length, n = values.shape

    result = np.empty_like(
        values
    )

    result[0] = values[0]

    for number in range(n):

        queue = deque()

        column = values[
            :,
            number
        ]

        for t in range(1, length):

            previous = t - 1

            while (
                queue
                and queue[0] < t - window
            ):

                queue.popleft()

            while (
                queue
                and column[queue[-1]]
                >= column[previous]
            ):

                queue.pop()

            queue.append(
                previous
            )

            result[t, number] = (
                column[queue[0]]
            )

    return result


# ======================================================================
# MULTISCALE STATES
# ======================================================================
#
# NORMAL:
#     nema novog minimuma
#
# FIRST_LOW:
#     prvi novi minimum
#
# EXTENDED_LOW:
#     nastavak prethodnog novog minimuma
#
# RECOVERY:
#     rast posle prethodnog minimuma
#
# Pet skala daje pet nezavisnih oznaka stanja.
#
# ======================================================================

@dataclass
class LowHistory:

    states: np.ndarray

    patterns: np.ndarray

    deviation: np.ndarray


def build_low_history(
    incidence,
    k
):

    deviation = cumulative_deviation(
        incidence,
        k
    )

    length, n = deviation.shape

    states = np.zeros(
        (length, n, SCALES),
        dtype=np.int8
    )

    patterns = np.zeros(
        (length, n),
        dtype=np.int16
    )

    rising = np.zeros(
        (length, n),
        dtype=bool
    )

    rising[1:] = (
        deviation[1:]
        > deviation[:-1]
    )

    for scale, window in enumerate(
        WINDOWS
    ):

        previous_minimum = (
            rolling_previous_minimum(
                deviation,
                window
            )
        )

        low = (
            deviation
            < previous_minimum
        )

        low[0] = False

        prior_low = np.zeros_like(
            low
        )

        prior_low[1:] = low[:-1]

        first = (
            low & ~prior_low
        )

        extended = (
            low & prior_low
        )

        recovery = (
            ~low
            & prior_low
            & rising
        )

        current = states[
            :,
            :,
            scale
        ]

        current[first] = FIRST_LOW

        current[extended] = EXTENDED_LOW

        current[recovery] = RECOVERY

        patterns |= (
            low.astype(np.int16)
            << scale
        )

    require(
        np.all(states >= 0)
        and np.all(states < STATE_COUNT),
        "Neispravna stanja minimuma."
    )

    require(
        np.all(patterns >= 0)
        and np.all(patterns < PATTERN_COUNT),
        "Neispravan kolektivni obrazac."
    )

    return LowHistory(
        states=states,
        patterns=patterns,
        deviation=deviation
    )


# ======================================================================
# ADAPTIVNA MEMORIJA REAKCIJA
# ======================================================================
#
# Za svaki broj, skalu i stanje pratimo kako
# se broj ponasao u sledecem kolu.
#
# Za predikciju t koriste se samo poznate
# reakcije iz kola pre t.
#
# Memorija pojedinacnog broja povezuje se
# sa iskustvom ostalih brojeva u istom stanju.
#
# ======================================================================

@dataclass
class ReactionHistory:

    hits: np.ndarray

    exposure: np.ndarray

    pooled: np.ndarray

    states: np.ndarray

    patterns: np.ndarray

    draws: np.ndarray


def build_reaction_history(
    draws,
    incidence,
    low_history,
    k
):

    count, n = incidence.shape

    observations = np.zeros(
        (n, SCALES, STATE_COUNT),
        dtype=np.float64
    )

    successes = np.zeros_like(
        observations
    )

    pooled_observations = np.zeros(
        (SCALES, STATE_COUNT),
        dtype=np.float64
    )

    pooled_successes = np.zeros_like(
        pooled_observations
    )

    history_hits = np.zeros(
        (count + 1, n, SCALES),
        dtype=np.float64
    )

    history_exposure = np.zeros_like(
        history_hits
    )

    history_pooled = np.zeros_like(
        history_hits
    )

    number_index = np.arange(
        n
    )[:, None]

    scale_index = np.arange(
        SCALES
    )[None, :]

    for t in range(count + 1):

        state = low_history.states[t]

        selected = (
            number_index,
            scale_index,
            state
        )

        history_hits[t] = successes[
            selected
        ]

        history_exposure[t] = observations[
            selected
        ]

        total_known = float(
            pooled_observations.sum()
        )

        if total_known > 0.0:

            overall = (
                pooled_successes.sum()
                / total_known
            )

        else:

            # Pocetna referenca iz kardinalnosti.
            # Prva predikcija se ne ocenjuje.

            overall = k / n

        pooled_rate = np.divide(
            pooled_successes + overall,
            pooled_observations + 1.0
        )

        history_pooled[t] = pooled_rate[
            scale_index,
            state
        ]

        if t == count:
            break

        outcome = incidence[t].astype(
            np.float64
        )

        # Tek sada se poznati rezultat dodaje
        # prethodno formiranom stanju.

        observations[selected] += 1.0

        successes[selected] += (
            outcome[:, None]
        )

        for scale in range(SCALES):

            current = state[:, scale]

            pooled_observations[scale] += (
                np.bincount(
                    current,
                    minlength=STATE_COUNT
                )
            )

            pooled_successes[scale] += (
                np.bincount(
                    current,
                    weights=outcome,
                    minlength=STATE_COUNT
                )
            )

    require(
        np.all(
            history_hits <= history_exposure
        ),
        "Broj uspeha je veci od broja posmatranja."
    )

    require(
        np.all(
            observations.sum(axis=2) == count
        ),
        "Nisu obradjena sva istorijska kola."
    )

    require(
        np.all(history_pooled > 0.0)
        and np.all(history_pooled < 1.0),
        "Neispravna objedinjena memorija."
    )

    return ReactionHistory(
        hits=history_hits,
        exposure=history_exposure,
        pooled=history_pooled,
        states=low_history.states,
        patterns=low_history.patterns,
        draws=draws
    )


# ======================================================================
# QISKIT 4-QUBIT SCALE INTERFERENCE
# ======================================================================
#
# q0, q1, q2 = registar vremenskih skala
# q3         = reakcija broja
#
# Aktivne pozicije registra:
#
# 0 ->   5 kola
# 1 ->  10 kola
# 2 ->  20 kola
# 3 ->  50 kola
# 4 -> 100 kola
#
# Preostale tri pozicije nisu aktivne.
#
# Kvantno stanje skale:
#
# sqrt(1-p_s)|0> + sqrt(p_s)|1>
#
# Svaka skala dobija fazu prema trenutnom
# stanju minimuma i reakciji.
#
# ================================================================

@lru_cache(maxsize=1)
def scale_basis():

    dimension = 8

    first = np.zeros(
        dimension,
        dtype=np.complex128
    )

    first[0] = 1.0

    symmetric = np.zeros(
        dimension,
        dtype=np.complex128
    )

    symmetric[:SCALES] = (
        1.0 / math.sqrt(SCALES)
    )

    difference = (
        first - symmetric
    )

    difference /= np.linalg.norm(
        difference
    )

    basis = (
        np.eye(
            dimension,
            dtype=np.complex128
        )
        -
        2.0
        * np.outer(
            difference,
            difference.conj()
        )
    )

    require(
        np.allclose(
            basis @ first,
            symmetric,
            atol=TOL,
            rtol=0.0
        ),
        "Neispravna kvantna baza vremenskih skala."
    )

    require(
        np.allclose(
            basis.conj().T @ basis,
            np.eye(dimension),
            atol=TOL,
            rtol=0.0
        ),
        "Baza vremenskih skala nije unitarna."
    )

    basis.setflags(
        write=False
    )

    return basis


@lru_cache(maxsize=None)
def scale_readout_operator(phase):

    phase = float(phase)

    circuit = QuantumCircuit(4)

    # Fazna zavisnost reakcije i vremenske skale.

    circuit.cp(
        phase / 3.0,
        0,
        3
    )

    circuit.cp(
        -phase / 4.0,
        1,
        3
    )

    circuit.cp(
        phase / 5.0,
        2,
        3
    )

    # Interferencija pet vremenskih skala.

    circuit.append(
        UnitaryGate(
            scale_basis().conj().T,
            label="Scale-Interference"
        ),
        [0, 1, 2]
    )

    circuit.ry(
        phase / 8.0,
        3
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            np.eye(16),
            atol=TOL,
            rtol=0.0
        ),
        "Qiskit operator vremenskih skala nije unitaran."
    )

    active = np.asarray(
        [0, 1, 2, 3, 4, 8, 9, 10, 11, 12],
        dtype=np.int64
    )

    # Izlaz 0 = simetricni mod bez pogotka.
    # Izlaz 8 = simetricni mod sa pogotkom.

    readout = operator[
        np.ix_(
            [0, 8],
            active
        )
    ].copy()

    readout.setflags(
        write=False
    )

    return readout


# ======================================================================
# KVANTNO KODIRANJE REAKCIJE
# ======================================================================

def reaction_probabilities(
    hits,
    exposure,
    pooled,
    memory_scale
):

    probabilities = (
        hits + memory_scale * pooled
    ) / (
        exposure + memory_scale
    )

    require(
        np.all(np.isfinite(probabilities)),
        "Neispravna kvantna memorija reakcija."
    )

    require(
        np.all(probabilities > 0.0)
        and np.all(probabilities < 1.0),
        "Reakcije nisu u otvorenom intervalu verovatnoca."
    )

    return probabilities


def encoded_scale_amplitudes(
    probabilities,
    states,
    phase
):

    # Razlicita faza za prvo dostizanje minimuma,
    # produzeni pad i oporavak.

    phase_codes = np.asarray(
        [
            0.0,
            1.0,
            -1.0,
            0.5
        ],
        dtype=np.float64
    )

    relative = (
        phase
        * phase_codes[states]
    )

    zero = np.sqrt(
        1.0 - probabilities
    )

    one = (
        np.sqrt(probabilities)
        * np.exp(1j * relative)
    )

    amplitudes = np.concatenate(
        (
            zero,
            one
        ),
        axis=-1
    )

    amplitudes /= math.sqrt(
        SCALES
    )

    return amplitudes


def quantum_local_weights(
    history,
    parameters,
    start,
    stop
):

    probabilities = reaction_probabilities(
        history.hits[start:stop],
        history.exposure[start:stop],
        history.pooled[start:stop],
        parameters.memory_scale
    )

    states = history.states[
        start:stop
    ]

    amplitudes = encoded_scale_amplitudes(
        probabilities,
        states,
        parameters.phase
    )

    readout = scale_readout_operator(
        parameters.phase
    )

    measured = (
        amplitudes @ readout.T
    )

    zero_mass = (
        np.abs(
            measured[..., 0]
        ) ** 2
    )

    one_mass = (
        np.abs(
            measured[..., 1]
        ) ** 2
    )

    total = (
        zero_mass + one_mass
    )

    require(
        np.all(total > 1.0e-14),
        "Nestao je simetricni mod vremenskih skala."
    )

    # Ocekivanje Z u izabranom interferentnom modu.

    signal = (
        one_mass - zero_mass
    ) / total

    require(
        np.all(np.isfinite(signal)),
        "Neispravan kvantni signal reakcije."
    )

    require(
        np.all(
            np.abs(signal)
            <= 1.0 + TOL
        ),
        "Kvantni signal reakcije je van granica."
    )

    # Pozitivne lokalne mase.
    #
    # Ne koristi se rangiranje pojedinacnih brojeva.

    weights = np.exp(
        parameters.local_strength
        * signal
    )

    require(
        np.all(weights > 0.0),
        "Nepozitivne lokalne mase."
    )

    return weights


# ======================================================================
# KOLEKTIVNI OBRASCI SEDMORKE
# ======================================================================
#
# Svaki broj ima petobitnu oznaku:
#
# bit 0 = novi minimum na 5 kola
# bit 1 = novi minimum na 10 kola
# bit 2 = novi minimum na 20 kola
# bit 3 = novi minimum na 50 kola
# bit 4 = novi minimum na 100 kola
#
# Zajednicki obrazac sedmorke:
#
# h(S) = XOR svih sedam oznaka.
#
# Ovo nije filter parnosti loto brojeva.
#
# Svih 32 obrazaca ostaje dozvoljeno.
#
# ======================================================================

def observed_patterns(
    patterns,
    draws
):

    count = len(draws)

    selected = patterns[
        np.arange(count)[:, None],
        draws
    ]

    result = np.bitwise_xor.reduce(
        selected,
        axis=1
    )

    return result.astype(
        np.int16
    )


# ======================================================================
# EXACT XOR PARTITION
# ======================================================================
#
# D[j,h] =
#
# zbir proizvoda lokalnih kvantnih masa svih
# podskupova sa j brojeva i XOR obrascem h.
#
# Pri dodavanju broja i:
#
# D[j,h] += w_i * D[j-1,h XOR pattern_i]
#
# Izracunava se tacna normalizacija svih
# kombinacija bez njihovog nabrajanja.
#
# ======================================================================

def xor_partition_batch(
    weights,
    patterns,
    k
):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    patterns = np.asarray(
        patterns,
        dtype=np.int16
    )

    require(
        weights.shape == patterns.shape,
        "Neuskladjene lokalne mase i obrasci."
    )

    count, n = weights.shape

    require(
        1 <= k <= n,
        "Neispravna kardinalnost XOR raspodele."
    )

    require(
        np.all(weights > 0.0),
        "XOR zahteva pozitivne mase."
    )

    require(
        np.all(patterns >= 0)
        and np.all(patterns < PATTERN_COUNT),
        "Neispravan XOR obrazac."
    )

    table = np.zeros(
        (count, k + 1, PATTERN_COUNT),
        dtype=np.float64
    )

    table[:, 0, 0] = 1.0

    codes = np.arange(
        PATTERN_COUNT,
        dtype=np.int16
    )

    for number in range(n):

        maximum = min(
            k,
            number + 1
        )

        permutation = (
            patterns[:, number, None]
            ^ codes[None, :]
        )

        previous = table[
            :,
            :maximum,
            :
        ]

        # take_along_axis vraca novi niz.
        # Isti broj ne moze biti izabran dvaput.

        shifted = np.take_along_axis(
            previous,
            permutation[:, None, :],
            axis=2
        )

        table[
            :,
            1:maximum + 1,
            :
        ] += (
            weights[:, number, None, None]
            * shifted
        )

    result = table[
        :,
        k,
        :
    ].copy()

    require(
        np.all(np.isfinite(result)),
        "XOR mase nisu konacne."
    )

    require(
        np.all(result >= 0.0),
        "Negativna XOR masa."
    )

    require(
        np.all(
            result.sum(axis=1) > 0.0
        ),
        "Prazna XOR raspodela."
    )

    return result


def complete_partition_history(
    weights,
    patterns,
    k
):

    count = len(weights)

    result = np.empty(
        (count, PATTERN_COUNT),
        dtype=np.float64
    )

    for start in range(
        0,
        count,
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            count
        )

        result[start:stop] = (
            xor_partition_batch(
                weights[start:stop],
                patterns[start:stop],
                k
            )
        )

    return result


# ======================================================================
# QISKIT 5-QUBIT COLLECTIVE MEMORY
# ======================================================================
#
# Pet kubita predstavlja svih 32 zajednicka
# obrasca minimuma.
#
# Hadamard transformacija povezuje obrasce.
#
# RZ i kontrolisane faze odredjuju interferenciju
# pojedinacnih vremenskih skala.
#
# Memorija se azurira razlikom:
#
# stvarni kolektivni obrazac
# minus
# prethodno predvidjena osnovna raspodela.
#
# ======================================================================

@lru_cache(maxsize=None)
def collective_operator(angle):

    angle = float(angle)

    circuit = QuantumCircuit(
        SCALES
    )

    for qubit in range(SCALES):

        circuit.h(
            qubit
        )

    for qubit in range(SCALES):

        circuit.rz(
            angle * (qubit + 1) / SCALES,
            qubit
        )

    for qubit in range(SCALES - 1):

        circuit.cp(
            angle / (qubit + 2),
            qubit,
            qubit + 1
        )

    circuit.cp(
        -angle / 3.0,
        0,
        SCALES - 1
    )

    for qubit in range(SCALES):

        circuit.h(
            qubit
        )

    matrix = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    identity = np.eye(
        PATTERN_COUNT,
        dtype=np.complex128
    )

    require(
        np.allclose(
            matrix.conj().T @ matrix,
            identity,
            atol=TOL,
            rtol=0.0
        ),
        "Kolektivni Qiskit operator nije unitaran."
    )

    matrix.setflags(
        write=False
    )

    return matrix


# ======================================================================
# HRONOLOSKA MEMORIJA GRESKE
# ======================================================================
#
# Za svako kolo:
#
# r_t = observed_t - predicted_t
#
# Pre predikcije t koriste se samo prethodne
# greske.
#
# A_t = sum_{j<t} r_j
#
# Normalizovana amplituda memorije ulazi u
# petokubitni Qiskit operator.
#
# ======================================================================

def collective_factors(
    base_partition,
    outcomes,
    parameters
):

    count = len(
        base_partition
    )

    require(
        len(outcomes) == count - 1,
        "Neispravna duzina kolektivne memorije."
    )

    base_probability = (
        base_partition
        /
        base_partition.sum(
            axis=1,
            keepdims=True
        )
    )

    errors = (
        -base_probability[:-1].copy()
    )

    errors[
        np.arange(len(outcomes)),
        outcomes
    ] += 1.0

    require(
        np.allclose(
            errors.sum(axis=1),
            0.0,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Kolektivna greska nije centrirana."
    )

    accumulated = np.zeros(
        (count, PATTERN_COUNT),
        dtype=np.float64
    )

    # Greska t ulazi tek u sledecu predikciju.

    accumulated[1:] = np.cumsum(
        errors,
        axis=0
    )

    norms = np.linalg.norm(
        accumulated,
        axis=1
    )

    normalized = np.divide(
        accumulated,
        norms[:, None],
        out=np.zeros_like(
            accumulated
        ),
        where=(
            norms[:, None] > 1.0e-14
        )
    )

    operator = collective_operator(
        parameters.collective_angle
    )

    # Stvarne Qiskit amplitude kolektivnog stanja.

    propagated = (
        normalized.astype(np.complex128)
        @ operator.T
    )

    active = (
        norms > 1.0e-14
    )

    if np.any(active):

        output_norm = np.sum(
            np.abs(
                propagated[active]
            ) ** 2,
            axis=1
        )

        require(
            np.allclose(
                output_norm,
                1.0,
                atol=1.0e-8,
                rtol=0.0
            ),
            "Kolektivno kvantno stanje nije normalizovano."
        )

    # Referentna amplituda i propagirana memorija.
    #
    # Faktor odgovara interferentnoj masi
    # |1 + strength * amplitude|^2.

    factors = np.abs(
        1.0
        +
        parameters.collective_strength
        * propagated
    ) ** 2

    require(
        np.all(np.isfinite(factors)),
        "Kolektivna interferencija nije konacna."
    )

    require(
        np.all(factors > 0.0),
        "Nepozitivna kolektivna interferencija."
    )

    return factors


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
# ======================================================================
#
# Za sedmorku S:
#
# score(S) =
#
# product_{i in S} w_i
# *
# collective_factor[h(S)]
#
# Z = sum_h D[7,h] * collective_factor[h]
#
# P(S) = score(S) / Z
#
# Svaka sedmorka ima pozitivnu verovatnocu.
#
# ======================================================================

@dataclass
class ModelHistory:

    weights: np.ndarray

    patterns: np.ndarray

    xor_mass: np.ndarray

    factors: np.ndarray

    partition: np.ndarray

    outcome_patterns: np.ndarray

    losses: np.ndarray


def build_model_history(
    history,
    parameters,
    k
):

    count = len(
        history.draws
    )

    local_weights = quantum_local_weights(
        history,
        parameters,
        0,
        count + 1
    )

    patterns = history.patterns

    xor_mass = complete_partition_history(
        local_weights,
        patterns,
        k
    )

    outcome_patterns = observed_patterns(
        patterns[:-1],
        history.draws
    )

    factors = collective_factors(
        base_partition=xor_mass,
        outcomes=outcome_patterns,
        parameters=parameters
    )

    partition = np.sum(
        xor_mass * factors,
        axis=1
    )

    require(
        np.all(np.isfinite(partition)),
        "Zajednicka normalizacija nije konacna."
    )

    require(
        np.all(partition > 0.0),
        "Zajednicka normalizacija nije pozitivna."
    )

    rows = np.arange(
        count
    )

    selected_weights = local_weights[
        rows[:, None],
        history.draws
    ]

    selected_factors = factors[
        rows,
        outcome_patterns
    ]

    log_score = (
        np.log(
            selected_weights
        ).sum(axis=1)
        +
        np.log(
            selected_factors
        )
    )

    losses = (
        np.log(
            partition[:-1]
        )
        - log_score
    )

    require(
        np.all(np.isfinite(losses)),
        "NLL nije konacan."
    )

    require(
        np.all(losses >= -TOL),
        "Verovatnoca pojedinacnog ishoda veca od jedan."
    )

    return ModelHistory(
        weights=local_weights,
        patterns=patterns,
        xor_mass=xor_mass,
        factors=factors,
        partition=partition,
        outcome_patterns=outcome_patterns,
        losses=losses
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
# ======================================================================

@dataclass
class ValidationResult:

    parameters: Parameters

    nll: float


def prepare_history(
    draws,
    n,
    k
):

    incidence = incidence_matrix(
        draws,
        n
    )

    lows = build_low_history(
        incidence,
        k
    )

    return build_reaction_history(
        draws,
        incidence,
        lows,
        k
    )


def choose_parameters(
    draws,
    train_end,
    valid_end
):

    # Test podaci se ne prosledjuju
    # konstrukciji validacionog modela.

    history = prepare_history(
        draws[:valid_end],
        N,
        K
    )

    best_parameters = None
    best_loss = math.inf

    for parameters in PARAMETERS:

        model = build_model_history(
            history,
            parameters,
            K
        )

        loss = float(
            model.losses[
                train_end:valid_end
            ].mean()
        )

        require(
            math.isfinite(loss),
            "Validacioni NLL nije konacan."
        )

        if DETAILS:

            print(
                "PARAM",
                parameters,
                f"NLL {loss:.8f}"
            )

        if loss < best_loss:

            best_loss = loss
            best_parameters = parameters

        del model

    require(
        best_parameters is not None,
        "Nije izabran kvantni model."
    )

    return ValidationResult(
        parameters=best_parameters,
        nll=best_loss
    )


# ======================================================================
# NEXT DISTRIBUTION
# ======================================================================

@dataclass
class NextDistribution:

    weights: np.ndarray

    patterns: np.ndarray

    factors: np.ndarray

    xor_mass: np.ndarray

    partition: float

    n: int

    k: int


def next_distribution(
    model,
    k
):

    weights = model.weights[-1].copy()

    patterns = model.patterns[-1].copy()

    factors = model.factors[-1].copy()

    xor_mass = model.xor_mass[-1].copy()

    partition = float(
        model.partition[-1]
    )

    require(
        np.all(weights > 0.0),
        "NEXT ima nepozitivne lokalne mase."
    )

    require(
        np.all(factors > 0.0),
        "NEXT ima nepozitivne kolektivne mase."
    )

    require(
        abs(
            float(
                np.dot(
                    xor_mass,
                    factors
                )
            )
            - partition
        ) <= 1.0e-9 * max(1.0, partition),
        "NEXT normalizacija nije dosledna."
    )

    return NextDistribution(
        weights=weights,
        patterns=patterns,
        factors=factors,
        xor_mass=xor_mass,
        partition=partition,
        n=len(weights),
        k=k
    )


def combination_probability(
    distribution,
    indices
):

    indices = np.asarray(
        indices,
        dtype=np.int64
    )

    require(
        len(indices) == distribution.k,
        "Neispravna kardinalnost kombinacije."
    )

    require(
        len(np.unique(indices)) == distribution.k,
        "Duplikati u kombinaciji."
    )

    pattern = int(
        np.bitwise_xor.reduce(
            distribution.patterns[indices]
        )
    )

    local_mass = float(
        np.prod(
            distribution.weights[indices]
        )
    )

    score = (
        local_mass
        * distribution.factors[pattern]
    )

    return check_probability(
        score / distribution.partition
    )


# ======================================================================
# NEZAVISNA NORMALIZACIJA PREKO WALSH TRANSFORMACIJE
# ======================================================================
#
# XOR konvolucija se dijagonalizuje
# Walsh-Hadamard transformacijom.
#
# Za svaki karakter u:
#
# F_u(z) = product_i (
#     1 + z*w_i*(-1)^<u,pattern_i>
# )
#
# Koeficijent z^7 daje transformisane
# mase sedmorki.
#
# Inverzna transformacija vraca D[7,h].
#
# ======================================================================

@lru_cache(maxsize=1)
def walsh_matrix():

    matrix = np.ones(
        (1, 1),
        dtype=np.float64
    )

    for _ in range(SCALES):

        matrix = np.block(
            [
                [matrix, matrix],
                [matrix, -matrix]
            ]
        )

    require(
        matrix.shape == (
            PATTERN_COUNT,
            PATTERN_COUNT
        ),
        "Neispravna Walsh matrica."
    )

    require(
        np.allclose(
            matrix @ matrix.T,
            PATTERN_COUNT
            * np.eye(PATTERN_COUNT),
            atol=TOL,
            rtol=0.0
        ),
        "Walsh transformacija nije ortogonalna."
    )

    matrix.setflags(
        write=False
    )

    return matrix


def independent_walsh_partition(
    distribution
):

    walsh = walsh_matrix()

    k = distribution.k

    table = np.zeros(
        (PATTERN_COUNT, k + 1),
        dtype=np.float64
    )

    table[:, 0] = 1.0

    for i in range(
        distribution.n
    ):

        signed_weight = (
            walsh[
                :,
                int(distribution.patterns[i])
            ]
            * distribution.weights[i]
        )

        for selected in range(
            min(k, i + 1),
            0,
            -1
        ):

            table[:, selected] += (
                signed_weight
                * table[:, selected - 1]
            )

    reconstructed = (
        walsh.T @ table[:, k]
    ) / PATTERN_COUNT

    tolerance = (
        1.0e-9
        * max(
            1.0,
            float(
                distribution.xor_mass.max()
            )
        )
    )

    require(
        np.allclose(
            reconstructed,
            distribution.xor_mass,
            atol=tolerance,
            rtol=1.0e-9
        ),
        "XOR i Walsh normalizacija se razlikuju."
    )

    partition = float(
        np.dot(
            reconstructed,
            distribution.factors
        )
    )

    require(
        math.isclose(
            partition,
            distribution.partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9
        ),
        "Nezavisna normalizacija nije prosla."
    )

    return partition


# ======================================================================
# TACAN BROJ KOMBINACIJA
# ======================================================================

def check_combination_count(
    distribution
):

    unit_weights = np.ones(
        (1, distribution.n),
        dtype=np.float64
    )

    counts = xor_partition_batch(
        unit_weights,
        distribution.patterns[None, :],
        distribution.k
    )[0]

    expected = math.comb(
        distribution.n,
        distribution.k
    )

    require(
        int(round(float(counts.sum())))
        == expected,
        "Nisu obuhvacene sve kombinacije."
    )

    require(
        np.allclose(
            counts,
            np.rint(counts),
            atol=TOL,
            rtol=0.0
        ),
        "Broj kombinacija nije ceo."
    )

    return expected


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# P(i pripada S) = 1 - Z(bez i) / Z
#
# Marginale sluze samo za proveru raspodele.
# Ne koriste se za izbor NEXT sedmorke.
#
# ======================================================================

def exact_marginals(
    distribution
):

    n = distribution.n
    k = distribution.k

    reduced_weights = np.stack(
        [
            np.delete(
                distribution.weights,
                i
            )
            for i in range(n)
        ]
    )

    reduced_patterns = np.stack(
        [
            np.delete(
                distribution.patterns,
                i
            )
            for i in range(n)
        ]
    )

    reduced_mass = xor_partition_batch(
        reduced_weights,
        reduced_patterns,
        k
    )

    excluded = (
        reduced_mass
        @ distribution.factors
    )

    marginals = (
        1.0
        - excluded / distribution.partition
    )

    require(
        np.all(np.isfinite(marginals)),
        "Marginale nisu konacne."
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# EXACT GLOBAL MAP
# ======================================================================
#
# Stanje dinamickog programiranja:
#
# (selected, pattern, run)
#
# selected = broj do sada izabranih brojeva
# pattern  = zajednicki XOR obrazac
# run      = trenutni niz uzastopnih brojeva
#
# Za svaki broj postoje dve odluke:
#
# 1. Preskoci broj.
# 2. Ukljuci broj.
#
# Za identicno stanje zadrzava se najbolja putanja.
#
# Odbacena putanja ne moze postati bolja kasnije
# jer svi njeni buduci nastavci imaju iste faktore.
#
# ======================================================================

@dataclass(frozen=True)
class Candidate:

    score: float

    indices: tuple


@dataclass
class MAPResult:

    indices: tuple

    log_probability: float

    probability: float

    pattern: int

    states_examined: int


def update_candidate(
    table,
    key,
    candidate
):

    existing = table.get(
        key
    )

    if existing is None:

        table[key] = candidate

        return

    if candidate.score > existing.score:

        table[key] = candidate

        return

    if (
        candidate.score == existing.score
        and candidate.indices < existing.indices
    ):

        table[key] = candidate


def exact_global_map(
    distribution,
    max_run
):

    n = distribution.n
    k = distribution.k

    require(
        max_run >= 1,
        "Neispravno ogranicenje uzastopnih brojeva."
    )

    log_weights = np.log(
        distribution.weights
    )

    log_factors = np.log(
        distribution.factors
    )

    current = {
        (0, 0, 0): Candidate(
            score=0.0,
            indices=()
        )
    }

    states_examined = 0

    for number in range(n):

        following = {}

        remaining = (
            n - number - 1
        )

        current_pattern = int(
            distribution.patterns[number]
        )

        for state, candidate in current.items():

            selected, pattern, run = state

            states_examined += 1

            # ------------------------------------------------------
            # Odluka 1: broj nije izabran.
            # ------------------------------------------------------

            if selected + remaining >= k:

                key = (
                    selected,
                    pattern,
                    0
                )

                update_candidate(
                    following,
                    key,
                    candidate
                )

            # ------------------------------------------------------
            # Odluka 2: broj je izabran.
            # ------------------------------------------------------

            if selected >= k:
                continue

            if run >= max_run:
                continue

            if selected + 1 + remaining < k:
                continue

            new_pattern = (
                pattern ^ current_pattern
            )

            key = (
                selected + 1,
                new_pattern,
                run + 1
            )

            included = Candidate(
                score=(
                    candidate.score
                    + float(log_weights[number])
                ),
                indices=(
                    candidate.indices
                    + (number,)
                )
            )

            update_candidate(
                following,
                key,
                included
            )

        current = following

        require(
            len(current) > 0,
            "MAP nema dostupnih stanja."
        )

    best = None
    best_pattern = None

    for state, candidate in current.items():

        selected, pattern, run = state

        if selected != k:
            continue

        final = Candidate(
            score=(
                candidate.score
                + float(log_factors[pattern])
            ),
            indices=candidate.indices
        )

        if (
            best is None
            or final.score > best.score
            or (
                final.score == best.score
                and final.indices < best.indices
            )
        ):

            best = final
            best_pattern = pattern

    require(
        best is not None,
        "Globalni maksimum nije pronadjen."
    )

    require(
        len(best.indices) == k,
        "MAP ima pogresan broj clanova."
    )

    require(
        longest_run(best.indices) <= max_run,
        "MAP sadrzi nedozvoljen niz."
    )

    log_probability = (
        best.score
        - math.log(distribution.partition)
    )

    probability = check_probability(
        math.exp(log_probability)
    )

    direct_probability = combination_probability(
        distribution,
        best.indices
    )

    require(
        math.isclose(
            probability,
            direct_probability,
            rel_tol=1.0e-10,
            abs_tol=1.0e-15
        ),
        "MAP nije dosledan direktnoj verovatnoci."
    )

    return MAPResult(
        indices=best.indices,
        log_probability=log_probability,
        probability=probability,
        pattern=int(best_pattern),
        states_examined=states_examined
    )


# ======================================================================
# NEZAVISNA PROVERA MAKSIMUMA
# ======================================================================
#
# Obrnuta rekurzija racuna optimalni nastavak
# od zadnjeg broja prema prvom.
#
# ======================================================================

def verify_global_map(
    distribution,
    result,
    max_run
):

    n = distribution.n
    k = distribution.k

    log_weights = np.log(
        distribution.weights
    )

    log_factors = np.log(
        distribution.factors
    )

    @lru_cache(maxsize=None)
    def solve(
        index,
        selected,
        pattern,
        run
    ):

        if selected == k:

            return float(
                log_factors[pattern]
            )

        if index == n:
            return -math.inf

        if selected + n - index < k:
            return -math.inf

        skipped = solve(
            index + 1,
            selected,
            pattern,
            0
        )

        included = -math.inf

        if run < max_run:

            updated = (
                pattern
                ^ int(
                    distribution.patterns[index]
                )
            )

            included = (
                float(log_weights[index])
                +
                solve(
                    index + 1,
                    selected + 1,
                    updated,
                    run + 1
                )
            )

        return max(
            skipped,
            included
        )

    optimum = solve(
        0,
        0,
        0,
        0
    )

    expected = (
        optimum
        - math.log(
            distribution.partition
        )
    )

    require(
        abs(
            expected
            - result.log_probability
        ) < 1.0e-9,
        "Dve nezavisne MAP rekurzije se razlikuju."
    )

    solve.cache_clear()


# ======================================================================
# INTERNA PROVERA DETEKCIJE MINIMUMA
# ======================================================================

def check_low_detection():

    values = np.asarray(
        [
            [0, 0],
            [-1, 1],
            [-2, 0],
            [1, -1],
            [0, -2],
            [-1, 3],
            [-2, 2],
            [-3, 1],
        ],
        dtype=np.int64
    )

    for window in (
        1,
        2,
        3,
        5,
        10
    ):

        actual = rolling_previous_minimum(
            values,
            window
        )

        expected = np.empty_like(
            values
        )

        expected[0] = values[0]

        for t in range(
            1,
            len(values)
        ):

            expected[t] = values[
                max(0, t - window):t
            ].min(axis=0)

        require(
            np.array_equal(
                actual,
                expected
            ),
            "Detekcija prethodnog minimuma nije tacna."
        )


# ======================================================================
# INTERNA PROVERA QISKIT AMPLITUDA
# ======================================================================

def check_quantum_readout():

    probabilities = np.asarray(
        [
            0.13,
            0.24,
            0.17,
            0.21,
            0.19
        ],
        dtype=np.float64
    )

    states = np.asarray(
        [
            NORMAL,
            FIRST_LOW,
            EXTENDED_LOW,
            RECOVERY,
            FIRST_LOW
        ],
        dtype=np.int8
    )

    phase = 0.80

    active = encoded_scale_amplitudes(
        probabilities,
        states,
        phase
    )

    require(
        abs(
            float(np.vdot(active, active).real)
            - 1.0
        ) < TOL,
        "Ulaz vremenskih skala nije normalizovan."
    )

    full = np.zeros(
        16,
        dtype=np.complex128
    )

    full[:5] = active[:5]
    full[8:13] = active[5:]

    circuit = QuantumCircuit(4)

    circuit.cp(
        phase / 3.0,
        0,
        3
    )

    circuit.cp(
        -phase / 4.0,
        1,
        3
    )

    circuit.cp(
        phase / 5.0,
        2,
        3
    )

    circuit.append(
        UnitaryGate(
            scale_basis().conj().T
        ),
        [0, 1, 2]
    )

    circuit.ry(
        phase / 8.0,
        3
    )

    direct = Statevector(
        full
    ).evolve(
        circuit
    )

    expected = np.asarray(
        direct.data
    )[
        [0, 8]
    ]

    measured = (
        scale_readout_operator(phase)
        @ active
    )

    require(
        np.allclose(
            measured,
            expected,
            atol=1.0e-10,
            rtol=0.0
        ),
        "Qiskit interferencija skala nije dosledna."
    )

    first = collective_operator(
        0.35
    )

    second = collective_operator(
        1.15
    )

    require(
        np.linalg.norm(
            first - second
        ) > 1.0e-8,
        "Kolektivna kvantna faza nema uticaj."
    )


# ======================================================================
# MALI KONTROLNI PROBLEM
# ======================================================================

def internal_draws():

    return np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
            [0, 1, 3, 4, 7, 9, 10],
            [0, 2, 4, 5, 7, 8, 9],
        ],
        dtype=np.int16
    )


def check_small_problem():

    draws = internal_draws()

    n = 11
    k = 7

    history = prepare_history(
        draws,
        n,
        k
    )

    model = build_model_history(
        history,
        PARAMETERS[2],
        k
    )

    distribution = next_distribution(
        model,
        k
    )

    independent_walsh_partition(
        distribution
    )

    check_combination_count(
        distribution
    )

    result = exact_global_map(
        distribution,
        MAX_RUN
    )

    verify_global_map(
        distribution,
        result,
        MAX_RUN
    )

    brute_mass = 0.0
    brute_best = -math.inf

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    for indices in combinations(
        range(n),
        k
    ):

        probability = combination_probability(
            distribution,
            indices
        )

        brute_mass += probability

        brute_marginals[
            np.asarray(
                indices,
                dtype=np.int64
            )
        ] += probability

        if longest_run(indices) <= MAX_RUN:

            brute_best = max(
                brute_best,
                probability
            )

    require(
        abs(
            brute_mass - 1.0
        ) < 1.0e-9,
        "Mala raspodela nije normalizovana."
    )

    require(
        math.isclose(
            brute_best,
            result.probability,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12
        ),
        "MAP nije pronasao pravi maksimum."
    )

    marginals = exact_marginals(
        distribution
    )

    require(
        np.allclose(
            marginals,
            brute_marginals,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Tacne marginale nisu dosledne."
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def check_chronology():

    draws = internal_draws()

    n = 11
    k = 7

    parameters = PARAMETERS[1]

    full_history = prepare_history(
        draws,
        n,
        k
    )

    complete = build_model_history(
        full_history,
        parameters,
        k
    )

    for t in (
        3,
        5,
        8,
        10
    ):

        partial_history = prepare_history(
            draws[:t],
            n,
            k
        )

        partial = build_model_history(
            partial_history,
            parameters,
            k
        )

        require(
            np.allclose(
                complete.weights[t],
                partial.weights[-1],
                atol=TOL,
                rtol=0.0
            ),
            "Buduci podaci menjaju lokalne mase."
        )

        require(
            np.array_equal(
                complete.patterns[t],
                partial.patterns[-1]
            ),
            "Buduci podaci menjaju obrasce minimuma."
        )

        require(
            np.allclose(
                complete.factors[t],
                partial.factors[-1],
                atol=TOL,
                rtol=0.0
            ),
            "Buduci podaci menjaju kolektivne amplitude."
        )

        distribution = next_distribution(
            partial,
            k
        )

        probability = combination_probability(
            distribution,
            draws[t]
        )

        require(
            abs(
                -math.log(probability)
                - complete.losses[t]
            ) < 1.0e-9,
            "Hronoloska evaluacija nije dosledna."
        )


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj kombinacija za Loto 7/39."
    )

    require(
        WINDOWS == (5, 10, 20, 50, 100),
        "Nedostaje vremenska skala."
    )

    require(
        PATTERN_COUNT == 32,
        "Neispravan broj kolektivnih obrazaca."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        len(PARAMETERS) > 0,
        "Nema parametara za validaciju."
    )

    for parameters in PARAMETERS:

        require(
            parameters.memory_scale > 0.0,
            "Neispravna skala memorije."
        )

        require(
            parameters.local_strength > 0.0,
            "Neispravna lokalna jacina."
        )

        require(
            0.0 < parameters.collective_strength < 1.0,
            "Neispravna kolektivna jacina."
        )

        scale_readout_operator(
            parameters.phase
        )

        collective_operator(
            parameters.collective_angle
        )

    check_low_detection()

    check_quantum_readout()

    check_small_problem()

    check_chronology()


# ======================================================================
# REZULTAT
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float

    test_nll: float

    numbers: tuple

    probability: float

    parameters: Parameters

    distribution: NextDistribution

    marginals: np.ndarray

    pattern: int

    combination_count: int

    states_examined: int

    history_size: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    count = len(draws)

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        2 <= train_end < valid_end < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. HRONOLOSKA VALIDACIJA
    # --------------------------------------------------------------

    selection = choose_parameters(
        draws,
        train_end,
        valid_end
    )

    # --------------------------------------------------------------
    # 2. KOMPLETNA HRONOLOSKA MEMORIJA
    # --------------------------------------------------------------

    history = prepare_history(
        draws,
        N,
        K
    )

    model = build_model_history(
        history,
        selection.parameters,
        K
    )

    # --------------------------------------------------------------
    # 3. NEZAVISNA PROVERA VALIDACIJE
    # --------------------------------------------------------------

    repeated_validation = float(
        model.losses[
            train_end:valid_end
        ].mean()
    )

    require(
        abs(
            repeated_validation
            - selection.nll
        ) < 1.0e-9,
        "Ponovljena validacija nije dosledna."
    )

    # --------------------------------------------------------------
    # 4. HRONOLOSKI TEST
    # --------------------------------------------------------------
    #
    # Parametri su zakljucani pre testa.
    #
    # Reakcija svakog test kola ulazi u memoriju
    # tek nakon prethodno izracunate predikcije.
    # --------------------------------------------------------------

    test_nll = float(
        model.losses[
            valid_end:count
        ].mean()
    )

    require(
        math.isfinite(test_nll),
        "Test NLL nije konacan."
    )

    # --------------------------------------------------------------
    # 5. NEXT DISTRIBUCIJA
    # --------------------------------------------------------------

    distribution = next_distribution(
        model,
        K
    )

    require(
        len(model.weights) == count + 1,
        "Zavrsna memorija nije potpuna."
    )

    # --------------------------------------------------------------
    # 6. TACNA NORMALIZACIJA
    # --------------------------------------------------------------

    independent_walsh_partition(
        distribution
    )

    combination_count = check_combination_count(
        distribution
    )

    require(
        combination_count == TOTAL,
        "Nisu obuhvacene sve sedmorke."
    )

    marginals = exact_marginals(
        distribution
    )

    # --------------------------------------------------------------
    # 7. EXACT GLOBAL MAP
    # --------------------------------------------------------------

    result = exact_global_map(
        distribution,
        MAX_RUN
    )

    verify_global_map(
        distribution,
        result,
        MAX_RUN
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )

    return PredictionResult(
        path=path,
        validation_nll=selection.nll,
        test_nll=test_nll,
        numbers=numbers,
        probability=result.probability,
        parameters=selection.parameters,
        distribution=distribution,
        marginals=marginals,
        pattern=result.pattern,
        combination_count=combination_count,
        states_examined=result.states_examined,
        history_size=count
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        weight_difference = float(
            np.max(
                np.abs(
                    first.distribution.weights
                    - second.distribution.weights
                )
            )
        )

        factor_difference = float(
            np.max(
                np.abs(
                    first.distribution.factors
                    - second.distribution.factors
                )
            )
        )

        pattern_identity = np.array_equal(
            first.distribution.patterns,
            second.distribution.patterns
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif (
            weight_difference < 1.0e-11
            and factor_difference < 1.0e-11
            and pattern_identity
        ):

            print(
                "Kvantni modeli su numericki isti."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razlicita kvantna stanja daju isti NEXT."
            )

            print(
                "Marginalna provera nije utvrdila razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika margina | {marginal_difference:.12e}"
            )

            print(
                f"Razlika lokalna | {weight_difference:.12e}"
            )

            print(
                f"Razlika faktora | {factor_difference:.12e}"
            )

            print(
                f"Razlika MAP P   | {probability_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)

    print("Quantum New Low V1")

    print("5 | 10 | 20 | 50 | 100 Draw Dynamics")

    print("Qiskit Scale Interference | Quantum Reaction Memory")

    print("Exact XOR Distribution | Exact Global MAP")

    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"OBRAZAC    | {result.pattern:05b}"
        )

        print(
            f"KOMBINACIJE| {result.combination_count}"
        )

        print(
            f"MAP STANJA | {result.states_examined}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()

    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum New Low V1
5 | 10 | 20 | 50 | 100 Draw Dynamics
Qiskit Scale Interference | Quantum Reaction Memory
Exact XOR Distribution | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.55264079
TEST       | NLL 16.54594810
NEXT       | 08 25 26 29 34 35 37

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54727836
TEST       | NLL 16.56021939
NEXT       | 03 05 08 11 21 22 23

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54641381
TEST       | NLL 16.54829521
NEXT       | 07 23 30 33 34 35 37

==================================================================
"""



"""
Korisna ideja iz Krypterine strategije jeste praćenje novih lokalnih minimuma i ponašanja sistema nakon njihovog dostizanja.

Za NEXT:
- Kumulativno odstupanje pojavljivanja svakog broja.
- Lokalne minimume kroz 5, 10, 20, 50 i 100 kola.
- Razlikovanje prvog minimuma, produženog pada i oporavka.
- Kvantnu memoriju istorijskih reakcija nakon minimuma.
- Qiskit interferenciju između različitih vremenskih skala.
- Exact Global MAP.

Model uči da li posle minimuma sledi oporavak ili nastavak pada, bez unapred nametnutog povratka prema proseku.

Model razlikuje prvi minimum, nastavak pada i oporavak na svih pet vremenskih skala.

Svaki broj dobija pet oznaka za nove minimume, po jednu za svaku skalu. 
Za celu sedmorku model dodatno uči da li se na tim skalama češće javlja paran ili neparan broj novih minimuma. 
To je osobina zajedničke raspodele, bez zabrane bilo kog obrasca.


- Pet vremenskih skala — 5, 10, 20, 50 i 100 kola.
- Prepoznavanje novog minimuma, produženog pada i oporavka.
- Adaptivna kvantna memorija reakcija.
- Qiskit interferencija između vremenskih skala.
- Kvantna memorija zajedničkih obrazaca sedmorke.
- Exact Global MAP preko dinamičkog programiranja.

Bez klasičnog ML regresora. 
Model uči iz istorijskih reakcija i ne pretpostavlja da svaki pad mora biti praćen oporavkom.


Posebnost modela je dvostruka kvantna obrada. 
Prvo Qiskit kolo obrađuje reakcije pojedinačnih brojeva na pet vremenskih skala. 
Drugo obrađuje zajedničke obrasce minimuma cele sedmorke.

Istorijske reakcije evidentiraju se klasično. 
Oba simulirana kvantna kola neposredno utiču na NEXT.

Ugrađene su provere hronologije, detekcije minimuma, Qiskit amplituda, nezavisne Walsh-Hadamard normalizacije i globalnog maksimuma.
"""
