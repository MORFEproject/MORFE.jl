# Real Cholesky factorisation of symmetric positive-definite, fully non-resonant monomials.

"""
	_symmetric_real_operators(linear_terms) -> Bool

Whether every operator `Bₖ` is real-valued and exactly symmetric, the precondition of the
Cholesky path ([`_CholeskyPath`](@ref)). Then `L(s) = Σₖ sᵏ Bₖ` is real and symmetric for
every real superharmonic `s`, entry by entry and bit for bit, because the Horner pass
evaluates `L[i, j]` and `L[j, i]` from equal values in the same order. The symmetry check
is exact: operators assembled by integrating both triangles of every element matrix
differ by rounding and do not qualify (MORFEFerrite's structural assembly mirrors the
upper triangle for this reason).
"""
function _symmetric_real_operators(linear_terms)
    return all(linear_terms) do operator
        operator isa SparseMatrixCSC && eltype(operator) == Float64 &&
            issymmetric(operator)
    end
end

"""
	_CholeskyPath{Ti}

Real CHOLMOD Cholesky factorisation of `L(s)` for monomials whose bordered system needs no
LU factorisation. A monomial qualifies when

1. no master mode is resonant, so the bordered matrix is exactly `[L(s) 0; 0 I]` (the
   border columns are zero and every orthogonality row is the trivial row pinning
   `R[r, α] = 0`, with a zero right-hand side);
2. the superharmonic `s` is real, which with real symmetric operators makes `L(s)` real
   and symmetric;
3. `L(s)` is positive definite: a real, positive diagonal is checked first
   ([`_plausibly_positive_definite`](@ref)), and the factorisation decides the rest.

Then the bordered solve decouples into `L(s) x = b` and an unchanged border, and the
Cholesky factorisation solves the first block in real arithmetic: for the clamped SVK beam
with 146,421 DoFs, 1.2 s and a 0.6 GB factor against 12 s and 8.6 GB for the complex LU
of the bordered matrix. Property 1 of the bordered solve (see `EquationAssembly.jl`) does
not apply: without a resonant border there is no near-singular block whose stability
depends on exchanging rows across the border, and Cholesky of a positive-definite matrix
is backward stable without pivoting.

Undamped structural models meet conditions 1–3 at the monomials with `s = 0` (`z₁z̄₁`,
`z₁²z̄₁²`, frozen parameters), damped ones at all monomials with a real superharmonic. A
real but indefinite `L(s)` (`s` imaginary) is never attempted, nor one with a zero or
negative diagonal entry. A failed attempt — `L(s)` not positive definite despite a positive
diagonal, for instance a singular stiffness — disables the path for the rest of the solve,
so at most one Cholesky factorisation, a fraction of an LU one, is ever wasted.

# Fields

- `lower::Any` — the real lower triangle of `L(s)` as a `CHOLMOD.Sparse{Float64, Ti}` (lower
  storage, `stype = -1`), allocated by CHOLMOD and refactorised in place, so no copy is made
  per factorisation. Its pattern is fixed, so consecutive Cholesky solves share one symbolic
  analysis.
- `values::Vector{Float64}` — its value array, wrapped without copying; valid only while
  `lower` is.
- `factor::Any` — the CHOLMOD factor, `nothing` until the first successful factorisation.
- `real_part`, `imaginary_part`, `solution_real`, `solution_imaginary` — length-`FOM`
  workspaces splitting a complex right-hand side into the two real solves.

Both CHOLMOD objects are freed explicitly ([`_release_cholesky!`](@ref)) before every LU
factorisation, and the LU factor before every Cholesky one, so the peak memory never
exceeds that of the LU path alone. Nothing is left for the garbage collector, which cannot
run inside the next factorisation.
"""
mutable struct _CholeskyPath{Ti <: Integer}
    lower::Any
    values::Vector{Float64}
    factor::Any
    real_part::Vector{Float64}
    imaginary_part::Vector{Float64}
    solution_real::Vector{Float64}
    solution_imaginary::Vector{Float64}
end

"""
	_CholeskyPath(L_template) -> _CholeskyPath

Allocate the lower triangle of the `FOM × FOM` workspace `L_template` as a CHOLMOD sparse
matrix and write its pattern, then allocate the real workspaces. Called on the first
qualifying monomial after an LU solve, so models that never use the path never pay for it.
"""
function _CholeskyPath(L_template::SparseMatrixCSC{T, Ti}) where {T, Ti}
    n = size(L_template, 1)
    count = 0
    for column in 1:n, position in nzrange(L_template, column)

        L_template.rowval[position] >= column && (count += 1)
    end
    lower = CHOLMOD.allocate_sparse(n, n, count, true, true, -1, Float64, Ti)
    storage = unsafe_load(CHOLMOD.typedpointer(lower))
    colptr = unsafe_wrap(Array, Ptr{Ti}(storage.p), n + 1)
    rowval = unsafe_wrap(Array, Ptr{Ti}(storage.i), count)
    entry = 0
    colptr[1] = zero(Ti)
    for column in 1:n
        for position in nzrange(L_template, column)
            row = L_template.rowval[position]
            row >= column || continue
            entry += 1
            rowval[entry] = row - one(Ti)          # CHOLMOD indices are zero-based
        end
        colptr[column + 1] = Ti(entry)
    end
    values = unsafe_wrap(Array, Ptr{Float64}(storage.x), count)
    fill!(values, 0.0)
    return _CholeskyPath{Ti}(lower, values, nothing, zeros(n), zeros(n), zeros(n), zeros(n))
end

"""
	_plausibly_positive_definite(matrix) -> Bool

Necessary conditions for `L(s)` to be real and positive definite, checked before anything is
released or allocated. Every stored entry must have a zero imaginary part: true by
construction for real operators and a real `s`, so this only guards the eligibility rule.
Every diagonal entry must be stored and positive: this excludes, without a factorisation
attempt, indefinite matrices with a zero or negative diagonal, such as the zero pressure
block of a symmetric saddle-point model. A matrix that passes may still be indefinite; the
factorisation decides.
"""
function _plausibly_positive_definite(matrix::SparseMatrixCSC)
    values = nonzeros(matrix)
    all(value -> iszero(imag(value)), values) || return false
    rows = rowvals(matrix)
    @inbounds for column in axes(matrix, 2)
        range = nzrange(matrix, column)
        isempty(range) && return false
        position = searchsortedfirst(rows, column, first(range), last(range),
            Base.Order.Forward)
        (position <= last(range) && rows[position] == column) || return false
        real(values[position]) > 0 || return false
    end
    return true
end

"""
	_copy_lower!(path, L_template) -> nothing

Write the real parts of the lower triangle of `L(s)` into the CHOLMOD matrix `path.lower`,
in its column-major order.
"""
function _copy_lower!(path::_CholeskyPath, L_template::SparseMatrixCSC)
    values = path.values
    entry = 0
    @inbounds for column in axes(L_template, 2)
        for position in nzrange(L_template, column)
            L_template.rowval[position] >= column || continue
            entry += 1
            values[entry] = real(L_template.nzval[position])
        end
    end
    return nothing
end

"""
	_cholesky_factorise!(path) -> CHOLMOD factor or nothing

Factorise `path.lower`, reusing the symbolic analysis of the previous factor. Return
`nothing` when CHOLMOD reports that the matrix is not positive definite or raises a
recoverable exception; the caller then disables the path and solves by LU.
"""
function _cholesky_factorise!(path::_CholeskyPath)
    try
        if path.factor === nothing
            factor = cholesky(path.lower; check = false)
            if !issuccess(factor)
                Base.finalize(factor)
                return nothing
            end
            path.factor = factor
            return factor
        end
        factor = path.factor
        cholesky!(factor, path.lower; check = false)
        return issuccess(factor) ? factor : nothing
    catch error
        _is_unrecoverable_failure(error) && rethrow()
        return nothing
    end
end

# Whether SparseArrays defines CHOLMOD's in-place `ldiv!(x, F, b)` (Julia ≥ 1.12). Before
# it, the call resolves to LinearAlgebra's generic fallback instead.
const _CHOLMOD_IN_PLACE_LDIV = let
    signature = Tuple{Vector{Float64}, CHOLMOD.Factor{Float64, Int}, Vector{Float64}}
    which(ldiv!, signature).module === CHOLMOD
end

"""
	_cholmod_ldiv!(x, factor, b) -> x

Overwrite `x` with `factor \\ b` for a real CHOLMOD factor. SparseArrays gained the
in-place `ldiv!(x, F, b)` for CHOLMOD factors with Julia 1.12. Earlier versions resolve
that call to LinearAlgebra's generic fallback, which needs a two-argument `ldiv!(F, b)`
that CHOLMOD never defined and throws a `MethodError`, so they solve with the allocating
`factor \\ b`. The check is made once, at load time, on the method's owner.
"""
function _cholmod_ldiv!(x::Vector{Float64}, factor, b::Vector{Float64})
    _CHOLMOD_IN_PLACE_LDIV && return ldiv!(x, factor, b)
    return copyto!(x, factor \ b)
end

"""
	_CholeskyBordered{F, P}

The bordered solve of a qualifying monomial: `ldiv!(operator, x)` overwrites the first
`FOM` entries of `x` with `L(s)⁻¹ x[1:FOM]` by two real Cholesky solves (one for a real
`x`) and leaves the border entries unchanged, which is the identity block of `[L 0; 0 I]`.
It stands in for an LU factorisation in the backward-error check and iterative refinement.
The solves go through [`_cholmod_ldiv!`](@ref), in place from Julia 1.12 and allocating
before.
"""
struct _CholeskyBordered{F, P <: _CholeskyPath}
    factor::F
    path::P
end

function LinearAlgebra.ldiv!(operator::_CholeskyBordered, x::AbstractVector{T}) where {T}
    path = operator.path
    n = length(path.real_part)
    if T <: Complex
        @inbounds for i in 1:n
            path.real_part[i] = real(x[i])
            path.imaginary_part[i] = imag(x[i])
        end
        _cholmod_ldiv!(path.solution_real, operator.factor, path.real_part)
        _cholmod_ldiv!(path.solution_imaginary, operator.factor, path.imaginary_part)
        @inbounds for i in 1:n
            x[i] = complex(path.solution_real[i], path.solution_imaginary[i])
        end
    else
        @inbounds for i in 1:n
            path.real_part[i] = x[i]
        end
        _cholmod_ldiv!(path.solution_real, operator.factor, path.real_part)
        @inbounds for i in 1:n
            x[i] = path.solution_real[i]
        end
    end
    return x
end

"""
	_cholesky_candidate(state, superharmonic, resonance) -> Bool

The conditions of the Cholesky path that cost nothing to check: the path is enabled for
this solve, no master mode is resonant, and the superharmonic is real. The exact symmetry
of the operators is checked once, at the first candidate ([`_cholesky_operator!`](@ref)).
"""
function _cholesky_candidate(ss::SparseLinearSolverState, superharmonic, resonance)
    return ss.cholesky_enabled && !any(resonance) && isreal(superharmonic)
end

"""
	_cholesky_operator!(state, reuse) -> _CholeskyBordered or nothing

Return the Cholesky solve operator of the current monomial, factorising `L(s)` unless
`reuse` is set and the previous solve used the Cholesky path (exact factor reuse: the
caller guarantees the same matrix). At the first candidate of a solve, check that every
operator is real and exactly symmetric ([`_symmetric_real_operators`](@ref)); if one is not,
disable the path. Return `nothing`, leaving everything as it was, when `L(s)` fails the
necessary conditions of [`_plausibly_positive_definite`](@ref); and when the path cannot be
built or the factorisation fails, in which case the path is disabled and its storage freed
for the rest of the solve.

Once those conditions hold, the numeric LU factor is freed before CHOLMOD allocates
anything, so the two factors never coexist. The next LU solve recomputes it in any case:
exact reuse never reaches back across a Cholesky attempt.
"""
function _cholesky_operator!(ss::SparseLinearSolverState, reuse::Bool)
    if reuse && ss.last_factor === :cholesky
        path = ss.cholesky::_CholeskyPath
        return _CholeskyBordered(path.factor, path)
    end
    if ss.cholesky_operators !== nothing
        symmetric = _symmetric_real_operators(ss.cholesky_operators)
        ss.cholesky_operators = nothing
        if !symmetric
            ss.cholesky_enabled = false
            return nothing
        end
    end
    _plausibly_positive_definite(ss.L_template) || return nothing
    _release_lu_numeric!(ss)
    ss.last_factor = :none
    if ss.cholesky === nothing
        ss.cholesky = try
            _CholeskyPath(ss.L_template)
        catch error
            _is_unrecoverable_failure(error) && rethrow()
            ss.cholesky_enabled = false
            return nothing
        end
    end
    path = ss.cholesky::_CholeskyPath
    _copy_lower!(path, ss.L_template)
    factor = _cholesky_factorise!(path)
    if factor === nothing
        ss.cholesky_enabled = false
        _release_cholesky!(ss)
        return nothing
    end
    ss.last_factor = :cholesky
    ss.cholesky_factorisations += 1
    return _CholeskyBordered(factor, path)
end

"""
	_release_cholesky!(state) -> nothing

Free the CHOLMOD factor and the CHOLMOD copy of the lower triangle before an LU
factorisation, so that the LU and Cholesky factors never coexist; kept alive, they raised
the peak memory of the 146,421-DoF beam by 1 GB. Both are freed at once through their
finalisers rather than left to the garbage collector. The next qualifying monomial rebuilds
the path and analyses it again, a fraction of its numeric factorisation; consecutive
Cholesky solves still share one analysis.
"""
function _release_cholesky!(ss::SparseLinearSolverState)
    path = ss.cholesky
    path === nothing && return nothing
    path.factor === nothing || Base.finalize(path.factor)
    Base.finalize(path.lower)
    ss.cholesky = nothing
    return nothing
end
