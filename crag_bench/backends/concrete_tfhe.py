"""Real TFHE backend via Zama's Concrete (``concrete.fhe``).

This backend evaluates the control-heavy RAG operators (Sec. 2.3 / Sec. 5: top-k
comparisons, oblivious context selection, token-control argmax/stopping) with *genuine*
TFHE-style programmable bootstrapping, using Zama's Concrete compiler. Each primitive
is expressed as a tiny integer circuit that Concrete compiles (over an integer
*inputset* spanning the configured ``plaintext_bits`` precision) into an FHE program;
the program is then exercised with ``encrypt`` / ``run`` / ``decrypt`` and timed by the
benchmark's measurement layer. Op counts (notably :attr:`OpType.PBS` for every
table-lookup / comparison / select, which is where Concrete inserts a programmable
bootstrap) are recorded identically to the cost-model and numpy backends so a real run
is directly comparable on the cryptographic-metric axis.

Platform requirement
---------------------
**Concrete (``concrete-python``) is Linux/WSL only** -- there is no Windows wheel, so on
this Windows development box the import is expected to fail and the registry degrades to
the cost model. To run this backend, use a Linux machine or WSL and install once with::

    sudo apt install python3-pip && pip install concrete-python

The constructor raises a clear :class:`ImportError` (with this hint) when
``concrete.fhe`` is unavailable, so ``import crag_bench`` itself never fails.

Benchmark-only security note
----------------------------
This backend is a *per-op latency probe*, **not** a secure end-to-end protocol. Concrete
ciphertexts are circuit-specific (each compiled circuit owns its own keys), so a value
produced by one primitive cannot be fed as ciphertext into the next. To chain operators
we therefore **decrypt the cleartext integer between ops** and re-encrypt it under the
next circuit. That gives a faithful *measured cost* for each individual FHE primitive
(the thing the paper reports) while keeping the harness simple, but it means the
intermediate plaintext is exposed in process memory -- so this path must never be used
to actually protect data. The genuinely homomorphic work (compile + keygen + encrypt +
PBS/run + decrypt) is what is timed; the cleartext bookkeeping is just plumbing.

Implementation notes
--------------------
* Compiled circuits are **cached per (op, precision)** keyed on ``(op_name, bits)`` (and,
  for ``scalar_mul`` / ``pbs``, also on the constant / table identity) so a kernel that
  calls ``compare`` thousands of times pays the (slow) Concrete compilation -- and key
  generation -- exactly once. ``keygen`` is forced at compile time so first-run key
  material is not charged to the first op's measured latency.
* All randomness used to build deterministic inputsets flows through
  :func:`crag_bench.utils.seed.rng`.
* Values are kept in the unsigned range ``[0, 2**plaintext_bits)`` -- the message space
  TFHE/Concrete bootstraps over -- and ``encrypt_int`` clamps into that range.

API verification (concrete-python ~2.x, confirmed against docs.zama.org, June 2026)
-----------------------------------------------------------------------------------
* ``@fhe.compiler({"a": "encrypted", ...})`` decorates a plain Python function; the
  decorated object exposes ``.compile(inputset)`` returning a ``Circuit``.
  (docs.zama.org/concrete/get-started/quick_start)
* ``inputset`` for an N-arg function is an iterable of N-tuples (single-arg: an iterable
  of scalars). Confirmed format e.g. ``[(2, 3), (0, 0), ...]``.
* ``circuit.keygen()`` generates keys eagerly (otherwise lazy on first encrypt/run).
* ``circuit.encrypt(*args)`` returns a **single** ciphertext for one argument and a
  **tuple** of ciphertexts for >=2 arguments. (Per docs, if an arg is ``None`` it is
  echoed as ``None`` at that position.) We normalise both shapes below.
* ``circuit.run(*encrypted)`` evaluates; ``circuit.decrypt(result)`` returns the clear
  integer (or tuple for multi-output -- our circuits are single-output).
* ``fhe.LookupTable([...])`` then ``tbl[a]`` inside a compiler function realises an
  arbitrary univariate integer function via one programmable bootstrap. Confirmed:
  ``table = fhe.LookupTable([2, -1, 3, 0]); ... return table[x]``.
  (docs.zama.org/concrete .../table_lookups)
* Python comparisons (``a >= b``) and integer arithmetic (``a + b``, ``a * c``,
  ``b + sel*(a-b)``) on encrypted ints lift to encrypted ops; comparisons are evaluated
  via PBS and yield an encrypted 0/1. Confirmed in fhe_basics / table-lookup docs.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from ..crypto_params.security import tfhe_keymaterial_bytes
from ..utils.seed import rng
from .base import CT, BackendCapabilities, OpType, TFHEBackend, TFHEParams

_INSTALL_HINT = (
    "Concrete (concrete-python) is required for the real TFHE backend and is "
    "Linux/WSL only (no Windows wheel). Install on Linux/WSL with: "
    "`sudo apt install python3-pip && pip install concrete-python`."
)


def _import_fhe():
    """Import ``concrete.fhe`` or raise a clear, actionable ImportError."""
    try:
        import concrete.fhe as fhe  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised only off-Windows
        raise ImportError(
            f"Could not import 'concrete.fhe' ({exc}). {_INSTALL_HINT}"
        ) from exc
    return fhe


class ConcreteTFHE(TFHEBackend):
    """Real TFHE control backend built on Zama Concrete (Sec. 5, control stages).

    Subclasses the spine :class:`TFHEBackend`; payloads in :class:`CT` are the cleartext
    integers produced by decrypting each primitive's circuit output (see the
    "benchmark-only security note" in the module docstring). Integer messages live in
    ``[0, 2**plaintext_bits)``.
    """

    def __init__(self, params: Optional[TFHEParams] = None) -> None:
        self._fhe = _import_fhe()        # raises ImportError early if missing
        # Compiled-circuit cache keyed by (op_name, precision_bits[, constant/table]).
        self._circuits: Dict[Tuple[str, int], Any] = {}
        super().__init__(params)

    # ----------------------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------------------
    def setup(self, params: TFHEParams) -> None:
        """Record precision/range and approximate key-material size.

        Concrete compiles its own circuit-specific keys lazily on first use; we report
        the literature-calibrated TFHE bootstrapping-key estimate so the eval-key-size
        metric is comparable to the other TFHE backends.
        """
        self.params = params
        bits = max(1, int(params.plaintext_bits))
        self._bits = bits
        self._modulus = 1 << bits           # message space size 2**b
        self._max_val = self._modulus - 1
        self._rng = rng(1234)
        self._key_bytes = int(tfhe_keymaterial_bytes(params))

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="concrete_tfhe",
            is_real=True,
            computes_values=True,
            supports_ckks=False,
            supports_tfhe=True,
            supports_bootstrap=False,
            supports_pbs=True,
            supports_conversion=False,
            max_slots=1,
            notes=("Real TFHE via Zama Concrete (Linux/WSL only); compiled integer "
                   f"circuits over {self._bits}-bit precision, cached per (op, bits). "
                   "Benchmark-only: cleartext is decrypted between ops."),
        )

    # ----------------------------------------------------------------------------------
    # Circuit compilation + caching
    # ----------------------------------------------------------------------------------
    def _inputset_1d(self):
        """Deterministic single-input inputset spanning the full message range.

        For a 1-arg compiler function the inputset is an iterable of scalars.
        """
        return [int(v) for v in range(self._modulus)]

    def _inputset_2d(self):
        """Deterministic two-input inputset covering range corners + random pairs.

        For a 2-arg compiler function the inputset is an iterable of 2-tuples.
        """
        pairs = []
        for a in (0, self._max_val):
            for b in (0, self._max_val):
                pairs.append((a, b))
        # A handful of random interior pairs improves Concrete's bit-width inference.
        n_extra = min(16, self._modulus * self._modulus)
        for a, b in self._rng.integers(0, self._modulus, size=(n_extra, 2)):
            pairs.append((int(a), int(b)))
        return pairs

    def _finalize(self, circ):
        """Force key generation now so first-op latency excludes one-time keygen.

        ``keygen`` is idempotent in Concrete; if a build is too old to expose it we
        silently skip (keys then generate lazily on first encrypt -- still correct).
        """
        keygen = getattr(circ, "keygen", None)
        if callable(keygen):
            try:
                keygen()
            except Exception:  # pragma: no cover - keygen present but unhappy build
                pass
        return circ

    def _compile(self, op_name: str, builder: Callable[[], Any]):
        """Compile (or fetch cached) the circuit for ``op_name`` at current precision.

        Any failure inside Concrete's compiler is surfaced as a single-line RuntimeError
        naming the op, so a kernel that hits an unsupported construct on the deployed
        build fails clearly instead of crashing deep inside the compiler.
        """
        key = (op_name, self._bits)
        circ = self._circuits.get(key)
        if circ is None:
            try:
                circ = self._finalize(builder())
            except Exception as exc:
                raise RuntimeError(
                    f"concrete_tfhe.{op_name}: circuit compilation failed ({exc})"
                ) from exc
            self._circuits[key] = circ
        return circ

    def _circuit_add(self):
        fhe = self._fhe

        def build():
            @fhe.compiler({"a": "encrypted", "b": "encrypted"})
            def f(a, b):
                return (a + b) % self._modulus
            return f.compile(self._inputset_2d())
        return self._compile("add", build)

    def _circuit_scalar_mul(self, c: int):
        """Scalar multiply circuits are specialised per (constant, precision)."""
        fhe = self._fhe
        c_mod = int(c) % self._modulus
        op_name = f"scalar_mul_{c_mod}"
        key = (op_name, self._bits)
        circ = self._circuits.get(key)
        if circ is None:
            def build():
                @fhe.compiler({"a": "encrypted"})
                def f(a):
                    return (a * c_mod) % self._modulus
                return f.compile(self._inputset_1d())
            try:
                circ = self._finalize(build())
            except Exception as exc:
                raise RuntimeError(
                    f"concrete_tfhe.scalar_mul: compilation failed for c={c_mod} ({exc})"
                ) from exc
            self._circuits[key] = circ
        return circ

    def _circuit_pbs(self, lut: Callable[[int], int]):
        """Compile a generic table-lookup circuit using a Concrete LookupTable.

        Concrete realises an arbitrary univariate integer table via a programmable
        bootstrap, so the LUT is materialised over the whole message range. The compiled
        circuit is cached per LUT identity so repeated PBS over the *same* table
        recompile once.
        """
        fhe = self._fhe
        try:
            table = [int(lut(v)) % self._modulus for v in range(self._modulus)]
        except Exception as exc:
            raise RuntimeError(
                f"concrete_tfhe.pbs: lut callable raised while materialising table ({exc})"
            ) from exc
        op_name = "pbs_" + ",".join(str(t) for t in table)
        key = (op_name, self._bits)
        circ = self._circuits.get(key)
        if circ is None:
            def build():
                tbl = fhe.LookupTable(table)

                @fhe.compiler({"a": "encrypted"})
                def f(a):
                    return tbl[a]      # univariate LUT -> one programmable bootstrap
                return f.compile(self._inputset_1d())
            try:
                circ = self._finalize(build())
            except Exception as exc:
                raise RuntimeError(
                    f"concrete_tfhe.pbs: LookupTable circuit compilation failed ({exc})"
                ) from exc
            self._circuits[key] = circ
        return circ

    def _circuit_compare(self, op: str):
        fhe = self._fhe
        if op not in (">=", ">", "<=", "<", "=="):
            raise RuntimeError(f"concrete_tfhe.compare: unsupported operator {op!r}")

        def build():
            @fhe.compiler({"a": "encrypted", "b": "encrypted"})
            def f(a, b):
                # Concrete lifts Python comparisons on encrypted ints to a 0/1 result
                # evaluated via a programmable bootstrap. Cast the boolean to an integer
                # so the circuit's output dtype is an unsigned int (clean 0/1 decrypt).
                if op == ">":
                    r = a > b
                elif op == "<=":
                    r = a <= b
                elif op == "<":
                    r = a < b
                elif op == "==":
                    r = a == b
                else:                  # default ">="
                    r = a >= b
                return r + 0           # bool -> {0,1} int
            return f.compile(self._inputset_2d())
        return self._compile(f"compare_{op}", build)

    def _circuit_mux(self):
        fhe = self._fhe

        def build():
            @fhe.compiler({"sel": "encrypted", "a": "encrypted", "b": "encrypted"})
            def f(sel, a, b):
                # sel in {0,1}: select a when sel==1 else b, as an integer circuit.
                return b + sel * (a - b)
            inputset = []
            for s in (0, 1):
                for a in (0, self._max_val):
                    for bb in (0, self._max_val):
                        inputset.append((s, a, bb))
            n_extra = 16
            for a, bb in self._rng.integers(0, self._modulus, size=(n_extra, 2)):
                inputset.append((int(self._rng.integers(0, 2)), int(a), int(bb)))
            return f.compile(inputset)
        return self._compile("mux", build)

    # ----------------------------------------------------------------------------------
    # Robust encrypt / run / decrypt plumbing
    # ----------------------------------------------------------------------------------
    @staticmethod
    def _as_enc_args(enc) -> tuple:
        """Normalise ``circuit.encrypt`` output into a positional-args tuple for ``run``.

        Concrete returns a single ciphertext for a 1-arg circuit and a tuple for >=2
        args; this collapses both into a tuple suitable for ``circuit.run(*args)``.
        """
        return enc if isinstance(enc, tuple) else (enc,)

    def _evaluate(self, op_name: str, circ, *clear_args: int) -> int:
        """encrypt -> run -> decrypt one circuit on cleartext ints, returning the result.

        Wraps the whole Concrete round-trip so any per-op API/runtime failure raises a
        single-line RuntimeError naming ``op_name`` instead of crashing cryptically.
        """
        try:
            enc = circ.encrypt(*[int(x) for x in clear_args])
            out = circ.run(*self._as_enc_args(enc))
            return int(circ.decrypt(out))
        except Exception as exc:
            raise RuntimeError(
                f"concrete_tfhe.{op_name}: encrypt/run/decrypt failed ({exc})"
            ) from exc

    def _ct(self, value: int) -> CT:
        v = int(value) % self._modulus
        return CT(payload=v, slots=1, level=0, kind="tfhe",
                  meta={"value": v, "bits": self._bits})

    # ----------------------------------------------------------------------------------
    # Encryption
    # ----------------------------------------------------------------------------------
    def _clamp(self, value: int) -> int:
        return int(value) % self._modulus

    def encrypt_int(self, value: int) -> CT:
        """Encrypt ``value`` into the ``plaintext_bits`` message space.

        Concrete ciphertexts are circuit-specific, so we keep the cleartext integer in
        the handle and (lazily) re-encrypt under the circuit that consumes it. This
        keeps single-value ``encrypt_int`` cheap while still counting the TFHE encrypt.
        """
        v = self._clamp(value)
        self.counter.record(OpType.TFHE_ENCRYPT, 1)
        return CT(payload=v, slots=1, level=0, kind="tfhe",
                  meta={"value": v, "bits": self._bits})

    def decrypt_int(self, ct: CT) -> Any:
        """Read back the cleartext integer tracked on the handle.

        Because each primitive already decrypts its circuit output and stores the clear
        value on the returned :class:`CT`, decryption here is a lookup -- it records the
        TFHE decrypt for op-count parity with the other backends.
        """
        self.counter.record(OpType.TFHE_DECRYPT, 1)
        meta = ct.meta or {}
        if "value" in meta:
            return int(meta["value"])
        return int(ct.payload if ct.payload is not None else 0)

    def _value_of(self, ct: CT) -> int:
        """Resolve a handle to its current integer value."""
        meta = ct.meta or {}
        if "value" in meta:
            return int(meta["value"])
        return int(ct.payload if ct.payload is not None else 0)

    # ----------------------------------------------------------------------------------
    # Primitives
    # ----------------------------------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        """LWE addition (mod 2**bits). Cheap: no programmable bootstrap."""
        circ = self._circuit_add()
        val = self._evaluate("add", circ, self._value_of(a), self._value_of(b))
        self.counter.record(OpType.TFHE_ADD, 1)
        return self._ct(val)

    def scalar_mul(self, a: CT, c: int) -> CT:
        """Multiply an LWE ciphertext by a public scalar (no bootstrap)."""
        circ = self._circuit_scalar_mul(c)
        val = self._evaluate("scalar_mul", circ, self._value_of(a))
        self.counter.record(OpType.TFHE_SCALAR_MUL, 1)
        return self._ct(val)

    def pbs(self, a: CT, lut: Callable[[int], int]) -> CT:
        """Programmable bootstrap: refresh ``a`` and apply integer table ``lut``.

        This is the dominant TFHE cost; Concrete realises the table lookup with one
        programmable bootstrap, recorded as :attr:`OpType.PBS`.
        """
        circ = self._circuit_pbs(lut)
        val = self._evaluate("pbs", circ, self._value_of(a))
        self.counter.record(OpType.PBS, 1)
        return self._ct(val)

    def compare(self, a: CT, b: CT, op: str = ">=") -> CT:
        """Encrypted comparison returning an encrypted boolean (0/1).

        Comparison is implemented as a programmable bootstrap in Concrete, so it
        records one :attr:`OpType.PBS` in addition to :attr:`OpType.COMPARE`.
        """
        circ = self._circuit_compare(op)
        val = self._evaluate("compare", circ, self._value_of(a), self._value_of(b))
        self.counter.record(OpType.COMPARE, 1)
        self.counter.record(OpType.PBS, 1)
        return self._ct(1 if val else 0)

    def mux(self, sel: CT, a: CT, b: CT) -> CT:
        """Controlled select (CMUX): returns ``a`` if ``sel==1`` else ``b``.

        Realised as a bootstrapped integer circuit ``b + sel*(a-b)``, recorded as
        :attr:`OpType.MUX` plus one :attr:`OpType.PBS`.
        """
        circ = self._circuit_mux()
        s = 1 if self._value_of(sel) else 0
        val = self._evaluate("mux", circ, s, self._value_of(a), self._value_of(b))
        self.counter.record(OpType.MUX, 1)
        self.counter.record(OpType.PBS, 1)
        return self._ct(val)
