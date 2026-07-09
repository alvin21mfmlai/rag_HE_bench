"""Real TFHE / binFHE backend via OpenFHE (Linux / HPC target).

This module implements :class:`OpenFHETFHE`, a genuine TFHE-style control backend built on
OpenFHE's **binFHE** context (FHEW/TFHE; CGGI/GINX, DM/AP or LMKCDEY bootstrapping). It
powers the control-heavy RAG stages s3 (top-k), s4 (context selection) and s6 (token
control) of the operator map (Table 1), where the dominant cost is programmable
bootstrapping (PBS).

Implemented primitives:
  * encryption / decryption of small integers (``Encrypt`` / ``Decrypt``);
  * arbitrary-function programmable bootstrapping for LUT evaluation
    (``GenerateLUTviaFunction`` + ``EvalFunc``), used for ``pbs``, ``scalar_mul`` and the
    equality branch of ``compare``;
  * sign / step evaluation (``EvalSign``) used by ``compare`` / ``sign`` / argmax;
  * boolean gates (``EvalBinGate``) used by the Boolean multiplexer (CMUX) select.

Op counts are recorded identically to every other backend so a cost-model run and a real
run remain comparable on the cryptographic-metric axis. The OpType keys are unchanged.

API verification (openfhe-python ~1.5/1.6, bindings in ``src/lib/binfhe_bindings.cpp`` and
the official ``examples/binfhe/{eval-function,eval-sign}.py``):

  * The binFHE enums are exposed both namespaced and at module top level:
    ``BINFHE_OUTPUT.{FRESH,BOOTSTRAPPED,LARGE_DIM,SMALL_DIM}``, ``BINGATE.{AND,OR,...}``,
    ``BINFHE_METHOD.{GINX,AP,LMKCDEY}`` and ``BINFHE_PARAMSET.{STD128,STD192,STD256,...}``
    are all also bound as plain module attributes (``ofhe.FRESH``, ``ofhe.AND`` ...). We
    prefer the namespaced enum and fall back to the bare attribute.
  * ``Encrypt(sk, m, output=BOOTSTRAPPED, p=4, mod=0)``  -- for large-precision (non-Boolean)
    messages used by EvalFunc/EvalSign you MUST pass ``output=LARGE_DIM`` and the plaintext
    modulus ``p`` (and, for EvalSign, a large ciphertext modulus ``mod=Q``). Verified vs
    eval-function.py (``Encrypt(sk, i % p, BINFHE_OUTPUT.LARGE_DIM, p)``) and eval-sign.py
    (``Encrypt(sk, ..., output=BINFHE_OUTPUT.LARGE_DIM, p=p, mod=Q)``).
  * ``GenerateLUTviaFunction(f, p)`` -- ``f`` is a TWO-argument Python function ``f(m, p)``
    returning an int (wrapped to ``NativeInteger``); ``EvalFunc(ct, LUT)`` evaluates it.
    Verified vs the wrapper ``GenerateLUTviaFunctionWrapper`` and eval-function.py.
  * ``EvalSign(ct, schemeSwitch=False)`` exists and extracts the MSB; it REQUIRES a
    large-precision context built with ``GenerateBinFHEContext(set, arbFunc=True, logQ=...)``
    and ciphertexts encrypted at LARGE_DIM with a large modulus. Verified vs eval-sign.py.
  * ``GenerateBinFHEContext`` has two overloads. The Boolean-only one is
    ``(set, method=GINX)``. The arbitrary-function one (needed by EvalFunc/EvalSign/
    EvalFloor/EvalDecomp) is ``(set, arbFunc, logQ=11, N=0, method=GINX,
    timeOptimization=False)``. We use the latter with ``arbFunc=True``.
  * binFHE in openfhe-python binds NO ciphertext arithmetic: there is **no** ``EvalAdd``,
    ``EvalSub`` or ``EvalConstMult`` (the C++ ``BinFHEContext`` has none either; ``EvalConstant``
    only encrypts a Boolean constant, and the LWE ciphertext class exposes no ``+``/``-``
    operators to Python). Two-ciphertext integer add/sub and ciphertext compare-by-difference
    are therefore NOT realizable through the current binding. We attempt the (build-specific)
    bound call where one might exist and otherwise raise a clear single-line RuntimeError
    naming the op, so the preflight reports exactly which ops the deployed build supports.

**Platform note.** OpenFHE ships a compiled native extension (``openfhe.openfhe``) that
frequently fails to load on Windows. This path therefore targets **Linux / HPC**; the
constructor guards the import and raises :class:`ImportError` from :meth:`OpenFHETFHE.setup`
on any failure so the registry degrades to cost-model / numpy emulation. Per-op failures
(unsupported on a given build) raise :class:`RuntimeError` from the individual method.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .base import (BackendCapabilities, CT, OpType, TFHEBackend, TFHEParams)


# --------------------------------------------------------------------------------------
# Guarded import of the OpenFHE native extension (binFHE symbols)
# --------------------------------------------------------------------------------------
def _import_openfhe():
    """Import OpenFHE and verify the binFHE part of the native extension loaded."""
    try:
        import importlib

        ofhe = importlib.import_module("openfhe")
        importlib.import_module("openfhe.openfhe")
        for sym in ("BinFHEContext",):
            if not hasattr(ofhe, sym):
                raise ImportError(f"OpenFHE missing expected binFHE symbol {sym!r}")
        return ofhe
    except Exception as exc:
        raise ImportError(
            "OpenFHE native extension unavailable; "
            "`from openfhe.openfhe import *` failed "
            f"({type(exc).__name__}: {exc}). This real TFHE/binFHE backend targets "
            "Linux/HPC where the compiled extension is present. Use the cost_model or "
            "numpy backend on this platform."
        ) from exc


class OpenFHETFHE(TFHEBackend):
    """Real TFHE / binFHE control backend via OpenFHE's ``BinFHEContext``.

    Messages are small integers in ``[0, p)`` over the binFHE large-precision plaintext
    space. ``pbs`` evaluates an arbitrary LUT via the functional bootstrap (the dominant
    control-stage cost), ``compare`` is realized as a sign test (``EvalSign``) or an
    equality LUT, ``scalar_mul`` is a single-operand LUT, and ``mux`` selects between two
    operands using a bootstrapped Boolean gate (CMUX).

    Real backend: ``is_real`` and ``computes_values`` are True and ``supports_pbs`` is
    advertised. Ops that the openfhe-python binding cannot express (two-ciphertext integer
    add/sub) raise a clear :class:`RuntimeError` naming the op.
    """

    def __init__(self, params: Optional[TFHEParams] = None) -> None:
        self._ofhe: Any = None
        self._ctx: Any = None
        self._sk: Any = None
        self._modulus: int = 0       # plaintext modulus p actually used for LUT/encrypt
        self._cipher_mod: int = 0    # large ciphertext modulus Q (for EvalSign), 0 = default
        self._enum: dict = {}
        super().__init__(params)

    # ----------------------------------------------------------------------------------
    # Capabilities
    # ----------------------------------------------------------------------------------
    @property
    def capabilities(self) -> BackendCapabilities:
        p = self.params
        return BackendCapabilities(
            name="openfhe_tfhe",
            is_real=True,
            computes_values=True,
            supports_ckks=False,
            supports_tfhe=True,
            supports_bootstrap=False,
            supports_pbs=True,
            supports_conversion=False,
            max_slots=1,
            notes=("Real binFHE (FHEW/TFHE) via OpenFHE BinFHEContext, large-precision "
                   "arbitrary-function mode (arbFunc=True) for EvalFunc/EvalSign. "
                   f"Linux/HPC. n={p.lwe_dim}, precision={p.plaintext_bits} bits, "
                   f"method={p.method}. Note: openfhe-python binFHE exposes no ct-ct "
                   "EvalAdd/EvalSub/EvalConstMult; add/sub raise RuntimeError."),
        )

    # ----------------------------------------------------------------------------------
    # Enum resolution (namespaced enum preferred; bare module attr as fallback)
    # ----------------------------------------------------------------------------------
    def _enum_val(self, enum_cls: str, name: str):
        """Resolve ``ofhe.<enum_cls>.<name>`` with a fallback to bare ``ofhe.<name>``.

        Both forms are bound by openfhe-python (the bindings cast every enumerator to a
        top-level module attribute as well), but the namespaced class may be absent on
        older builds, so we degrade gracefully.
        """
        ofhe = self._ofhe
        cls = getattr(ofhe, enum_cls, None)
        if cls is not None and hasattr(cls, name):
            return getattr(cls, name)
        if hasattr(ofhe, name):
            return getattr(ofhe, name)
        raise RuntimeError(
            f"openfhe_tfhe.setup: binFHE enum {enum_cls}.{name} not found on this "
            "OpenFHE build (neither namespaced nor as a module attribute)."
        )

    # ----------------------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------------------
    def setup(self, params: TFHEParams) -> None:
        """Build the binFHE context, generate the secret key and bootstrapping keys.

        Uses the *arbitrary-function* large-precision context overload
        ``GenerateBinFHEContext(set, arbFunc=True, logQ, N=0, method, timeOptimization)``
        so that EvalFunc / EvalSign / EvalFloor / EvalDecomp are usable (the Boolean-only
        ``GenerateBinFHEContext(set, method)`` overload does NOT support them).

        Raises :class:`ImportError` when the native extension is missing so the registry
        can degrade gracefully.
        """
        ofhe = _import_openfhe()
        self._ofhe = ofhe
        p = params

        ctx = ofhe.BinFHEContext()
        param_set = self._enum_val("BINFHE_PARAMSET", _binfhe_param_set_name(p.security_level))
        method = self._enum_val("BINFHE_METHOD", _binfhe_method_name(p.method))

        # Large ciphertext modulus exponent for EvalSign / large-precision PBS. logQ in the
        # official eval-sign.py is 17; 25 gives more headroom for multi-digit messages.
        # VERIFY ON VM: a build may cap logQ for a given param set -- if GenerateBinFHEContext
        # rejects this value, lower logQ (the eval-sign example uses 17).
        log_q = 25
        try:
            # Arbitrary-function overload: positional (set, arbFunc, logQ, N, method, timeOpt).
            ctx.GenerateBinFHEContext(param_set, True, log_q, 0, method, False)
            self._cipher_mod = 1 << log_q
        except Exception as exc_arb:
            # Fall back to the Boolean-only overload so that at least encrypt/decrypt and
            # EvalBinGate (mux) work; EvalFunc/EvalSign/EvalFloor will then be unavailable
            # and their methods will raise a clear per-op RuntimeError.
            try:
                ctx.GenerateBinFHEContext(param_set, method)
                self._cipher_mod = 0
            except Exception as exc_bool:
                raise RuntimeError(
                    "openfhe_tfhe.setup: GenerateBinFHEContext failed for both the "
                    f"arbitrary-function overload ({type(exc_arb).__name__}: {exc_arb}) and "
                    f"the Boolean overload ({type(exc_bool).__name__}: {exc_bool}). "
                    "VERIFY ON VM: confirm the param-set/method/logQ are supported."
                ) from exc_arb

        self._ctx = ctx
        self._sk = ctx.KeyGen()
        ctx.BTKeyGen(self._sk)          # bootstrapping + key-switching keys

        # Plaintext modulus p: use the binFHE max plaintext space for the chosen param set
        # (this is what GenerateLUTviaFunction/EvalFunc and EvalSign decoding expect),
        # capped so it covers the requested precision. GetMaxPlaintextSpace is bound.
        try:
            max_p = int(ctx.GetMaxPlaintextSpace())
        except Exception:
            max_p = 0
        requested = 1 << int(max(1, p.plaintext_bits))
        self._modulus = max_p if max_p > 0 else requested
        # Keep messages within the build's supported plaintext space.
        if max_p and requested < max_p:
            # Use a power-of-two sub-space the user asked for if it divides the max space,
            # otherwise stick with the full max space (LUT covers [0, p)).
            self._modulus = requested if (max_p % requested == 0) else max_p

        from ..crypto_params.security import tfhe_keymaterial_bytes
        self._key_bytes = int(tfhe_keymaterial_bytes(p))

    # ----------------------------------------------------------------------------------
    # (de)encryption
    # ----------------------------------------------------------------------------------
    def _wrap(self, payload: Any, value: Optional[int] = None) -> CT:
        meta = {} if value is None else {"value": int(value)}
        return CT(payload=payload, slots=1, level=0, scale_bits=0.0, kind="lwe", meta=meta)

    def encrypt_int(self, value: int) -> CT:
        """Encrypt a small non-negative integer message into an LWE ciphertext.

        Uses ``output=LARGE_DIM`` with plaintext modulus ``p`` (and large ciphertext
        modulus ``Q`` when available) as required for EvalFunc / EvalSign downstream.
        """
        v = int(value) % self._modulus
        out = self._enum_val("BINFHE_OUTPUT", "LARGE_DIM")
        try:
            if self._cipher_mod:
                ct = self._ctx.Encrypt(self._sk, v, out, self._modulus, self._cipher_mod)
            else:
                ct = self._ctx.Encrypt(self._sk, v, out, self._modulus)
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.encrypt_int: BinFHEContext.Encrypt failed "
                f"({type(exc).__name__}: {exc}). Expected signature "
                "Encrypt(sk, m, output=LARGE_DIM, p, mod=Q)."
            ) from exc
        self.counter.record(OpType.TFHE_ENCRYPT, 1)
        return self._wrap(ct, v)

    def decrypt_int(self, ct: CT) -> Any:
        """Decrypt an LWE ciphertext back to its integer message."""
        self.counter.record(OpType.TFHE_DECRYPT, 1)
        try:
            v = self._ctx.Decrypt(self._sk, ct.payload, self._modulus)
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.decrypt_int: BinFHEContext.Decrypt failed "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        return int(v)

    # ----------------------------------------------------------------------------------
    # Primitives
    # ----------------------------------------------------------------------------------
    def add(self, a: CT, b: CT) -> CT:
        """LWE addition of two ciphertexts (bootstrap-free, in principle).

        NOTE: openfhe-python's binFHE binding exposes **no** ciphertext ``EvalAdd`` (the
        C++ ``BinFHEContext`` has none, and ``LWECiphertext`` exposes no ``+`` operator to
        Python). We try a build-specific ``EvalAdd`` if one happens to be present and
        otherwise raise a clear single-line error so the preflight flags it.
        """
        fn = getattr(self._ctx, "EvalAdd", None)
        if fn is None:
            raise RuntimeError(
                "openfhe_tfhe.add: BinFHEContext.EvalAdd unbound in openfhe-python "
                "(binFHE exposes no ciphertext-ciphertext integer addition). Two-ct "
                "add is unavailable on this build; route additive control through CKKS "
                "or the numpy/cost_model backend."
            )
        try:
            res = fn(a.payload, b.payload)
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.add: EvalAdd raised ({type(exc).__name__}: {exc})."
            ) from exc
        self.counter.record(OpType.TFHE_ADD, 1)
        return self._wrap(res)

    def _sub_payload(self, a: CT, b: CT):
        """Best-effort homomorphic ``a-b`` payload, or raise naming the limitation."""
        fn = getattr(self._ctx, "EvalSub", None)
        if fn is None:
            raise RuntimeError(
                "openfhe_tfhe: BinFHEContext.EvalSub unbound in openfhe-python "
                "(binFHE exposes no ciphertext-ciphertext subtraction). Difference-based "
                "compare is unavailable on this build."
            )
        try:
            return fn(a.payload, b.payload)
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe: EvalSub raised ({type(exc).__name__}: {exc})."
            ) from exc

    def scalar_mul(self, a: CT, c: int) -> CT:
        """Multiply an LWE ciphertext by a public integer constant.

        binFHE has no ``EvalConstMult``; we realize it portably as a single-operand
        programmable bootstrap with the LUT ``v -> (c*v) mod p``. This costs one PBS but is
        correct on any build that supports EvalFunc. Counted as TFHE_SCALAR_MUL (plus the
        underlying PBS, matching every other backend's accounting of a bootstrapped op).
        """
        cc = int(c)
        mod = self._modulus

        def _lut(m, p):
            return (cc * int(m)) % int(p)

        try:
            lut_tab = self._ctx.GenerateLUTviaFunction(_lut, mod)
            res = self._ctx.EvalFunc(a.payload, lut_tab)
        except AttributeError as exc:
            raise RuntimeError(
                "openfhe_tfhe.scalar_mul: GenerateLUTviaFunction/EvalFunc unavailable "
                f"({exc}); requires a large-precision context (arbFunc=True). "
                "EvalConstMult is not provided by binFHE."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.scalar_mul: LUT-based const-mult failed "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        self.counter.record(OpType.PBS, 1)
        self.counter.record(OpType.TFHE_SCALAR_MUL, 1)
        return self._wrap(res)

    def pbs(self, a: CT, lut: Callable[[int], int]) -> CT:
        """Programmable bootstrap: refresh ``a`` and apply lookup table ``lut``.

        Built from ``GenerateLUTviaFunction(f, p)`` (where ``f`` is a TWO-arg function
        ``f(m, p)`` evaluated over the plaintext space ``[0, p)``) followed by
        ``EvalFunc(ct, lut)``. This is the dominant per-op cost of the control stages
        (Table 1). The user passes a 1-arg ``lut(m)``; we adapt it to the required
        ``(m, p)`` arity expected by the binding.
        """
        mod = self._modulus

        def _f(m, p):
            # Adapt the suite's 1-arg LUT to the binding's required 2-arg signature.
            return int(lut(int(m))) % int(p)

        try:
            lut_tab = self._ctx.GenerateLUTviaFunction(_f, mod)
            res = self._ctx.EvalFunc(a.payload, lut_tab)
        except AttributeError as exc:
            raise RuntimeError(
                "openfhe_tfhe.pbs: GenerateLUTviaFunction/EvalFunc unavailable "
                f"({exc}); the context must be built with arbFunc=True (large-precision). "
                "VERIFY ON VM: confirm GenerateBinFHEContext(set, True, logQ, ...) succeeded."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.pbs: functional bootstrap failed "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        self.counter.record(OpType.PBS, 1)
        return self._wrap(res)

    def compare(self, a: CT, b: CT, op: str = ">=") -> CT:
        """Encrypted comparison returning an encrypted boolean (0/1).

        Realized as a sign test on the difference ``a-b`` via ``EvalSign`` (one functional
        bootstrap; the MSB of a large-precision ciphertext). The result bit is adjusted to
        the requested operator. Equality uses a LUT on the difference magnitude.

        Because openfhe-python binds no ct-ct subtraction, the difference step delegates to
        :meth:`_sub_payload`, which raises a clear RuntimeError on builds lacking EvalSub --
        the preflight then reports compare as unsupported on that build.
        """
        if op in (">=", ">"):
            diff = self._sub_payload(a, b)                # sign(a-b)
        elif op in ("<=", "<"):
            diff = self._sub_payload(b, a)                # sign(b-a)
        elif op in ("==", "!="):
            # equality: (a-b) == 0  ->  LUT on the difference, mapping 0 -> 1 else 0.
            d = self._sub_payload(a, b)
            eq = self.pbs(self._wrap(d), lambda v: 1 if (v % self._modulus) == 0 else 0)
            self.counter.record(OpType.COMPARE, 1)
            if op == "!=":
                return self.pbs(eq, lambda v: 1 - (int(v) & 1))
            return eq
        else:
            raise ValueError(f"unsupported compare op {op!r}")

        fn = getattr(self._ctx, "EvalSign", None)
        if fn is None:
            raise RuntimeError(
                "openfhe_tfhe.compare: BinFHEContext.EvalSign unbound; requires a "
                "large-precision context (arbFunc=True). VERIFY ON VM."
            )
        try:
            res = fn(diff)
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.compare: EvalSign failed ({type(exc).__name__}: {exc}); "
                "it requires LARGE_DIM ciphertexts with a large modulus Q and arbFunc=True."
            ) from exc
        self.counter.record(OpType.SIGN, 1)
        self.counter.record(OpType.COMPARE, 1)
        return self._wrap(res)

    def mux(self, sel: CT, a: CT, b: CT) -> CT:
        """Controlled select (CMUX): return ``a`` if ``sel==1`` else ``b``.

        binFHE has no integer arithmetic select, so this is a **Boolean** CMUX built from
        bootstrapped gates: ``out = (sel AND a) OR (NOT sel AND b)``, valid when ``a``,
        ``b`` and ``sel`` are Boolean (0/1) ciphertexts -- the regime used by the top-k /
        token-control control logic. ``EvalBinGate`` takes a ``BINGATE`` enum
        (``AND``/``OR``/...) and is Boolean-only; using it on multi-bit integer messages is
        NOT meaningful, hence the Boolean contract documented here. Records GATE ops (each
        an independent bootstrap).

        VERIFY ON VM: if the control logic needs an *integer* select, route it through CKKS
        (b + sel*(a-b)) instead -- binFHE cannot express it without ct-ct arithmetic.
        """
        try:
            g_and = self._enum_val("BINGATE", "AND")
            g_or = self._enum_val("BINGATE", "OR")
        except RuntimeError as exc:
            raise RuntimeError(f"openfhe_tfhe.mux: {exc}") from exc

        gate = getattr(self._ctx, "EvalBinGate", None)
        not_fn = getattr(self._ctx, "EvalNOT", None)
        if gate is None or not_fn is None:
            raise RuntimeError(
                "openfhe_tfhe.mux: EvalBinGate/EvalNOT unbound; Boolean CMUX unavailable "
                "on this build."
            )
        try:
            sel_a = gate(g_and, sel.payload, a.payload)         # sel AND a
            self.counter.record(OpType.GATE, 1)
            nsel = not_fn(sel.payload)                          # NOT sel
            nsel_b = gate(g_and, nsel, b.payload)               # (NOT sel) AND b
            self.counter.record(OpType.GATE, 1)
            res = gate(g_or, sel_a, nsel_b)                     # OR
            self.counter.record(OpType.GATE, 1)
        except Exception as exc:
            raise RuntimeError(
                f"openfhe_tfhe.mux: EvalBinGate Boolean CMUX failed "
                f"({type(exc).__name__}: {exc}). EvalBinGate is Boolean-only; integer "
                "select is not supported by binFHE."
            ) from exc
        self.counter.record(OpType.MUX, 1)
        return self._wrap(res)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _binfhe_param_set_name(lam: int) -> str:
    """Map lambda (bits) to an OpenFHE binFHE parameter-set enumerator NAME.

    Names verified against the BINFHE_PARAMSET enum in openfhe-python bindings
    (STD128/STD192/STD256 plus *Q and *_3/_4 multi-digit variants). The plain STD128/192/256
    sets support the arbitrary-function (arbFunc=True) large-precision path.
    """
    table = {128: "STD128", 192: "STD192", 256: "STD256"}
    return table.get(int(lam), "STD128")


def _binfhe_method_name(method: str) -> str:
    """Map the configured bootstrapping method to the OpenFHE BINFHE_METHOD enumerator NAME.

    Verified names: GINX (CGGI/TFHE), AP (DM/FHEW), LMKCDEY. Anything else -> GINX.
    """
    m = str(method).upper()
    if m in ("GINX", "AP", "LMKCDEY"):
        return m
    return "GINX"
