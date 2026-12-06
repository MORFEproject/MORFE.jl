module MORFEArpackExt

using MORFE
using MORFE.SpectralDecomposition
using MORFE.SpectralDecomposition
using Arpack
using LinearAlgebra
using LinearMaps
using SparseArrays

# ── generalised_eigenpairs ─────────────────────────────────────────────────────

function MORFE.SpectralDecomposition.generalised_eigenpairs(
        A::AbstractMatrix,
        B::AbstractMatrix;
        nev::Integer,
        shift = nothing,
        which::Symbol = :LR,
        tol::Real = 0.0,
        maxiter::Integer = 3000,
        ncv::Union{Nothing, Integer} = nothing,
        v0 = nothing,
        ritzvec::Bool = true,
        sort_largest_real::Bool = false
)
    n = size(A, 1)
    @assert size(A, 2) == n "A must be square"
    @assert size(B, 1) == n && size(B, 2) == n "B must be square and match A size"
    @assert 0 <= nev <= n "nev must satisfy 0 < nev < size(A,1)"

    Tval = isnothing(shift) ? promote_type(eltype(A), eltype(B)) :
           promote_type(eltype(A), eltype(B), typeof(shift))
    Ac = sparse(Tval.(A))
    Bc = sparse(Tval.(B))

    ncv_eff = min(isnothing(ncv) ? max(Int(nev) + 30, 120) : Int(ncv), n - 1)
    v0_eff = isnothing(v0) ? nothing : Tval.(v0)

    base_eigs_kwargs = (
        nev = Int(nev),
        which = which,
        tol = Float64(tol),
        maxiter = Int(maxiter),
        ncv = ncv_eff,
        ritzvec = ritzvec
    )
    eigs_kwargs = isnothing(v0_eff) ? base_eigs_kwargs :
                  merge(base_eigs_kwargs, (v0 = v0_eff,))

    vals = Vector{Tval}()
    vecs = Matrix{Tval}(undef, n, 0)
    nconv = 0
    niter = 0
    nmult = 0
    resid = Tval[]

    if isnothing(shift)
        vals, vecs, nconv, niter, nmult, resid = eigs(Ac, Bc; eigs_kwargs...)
    else
        sigc = convert(Tval, shift)
        F = lu(Ac - sigc * Bc)
        T_lm = LinearMap{Tval}(n, n; ismutating = false) do x
            F \ (Bc * x)
        end
        mu, vecs, nconv, niter, nmult,
        resid = eigs(T_lm; merge(eigs_kwargs, (which = :LM,))...)

        tiny = eps(real(float(one(Tval))))
        mu_safe = similar(mu)
        for i in eachindex(mu)
            mu_safe[i] = abs(mu[i]) < tiny ? convert(Tval, tiny) : mu[i]
        end
        vals = sigc .+ inv.(mu_safe)
    end

    if sort_largest_real
        vals, vecs = MORFE.SpectralDecomposition._sort_largest_real(vals, vecs)
    end

    return (
        values = vals,
        vectors = vecs,
        nconv = nconv,
        niter = niter,
        nmult = nmult,
        resid = resid
    )
end

# ── ArpackEigensolver.solve ────────────────────────────────────────────────────

function MORFE.SpectralDecomposition.eigensolve(
        model::MORFE.FullOrderModel.NthOrderModel,
        solver::MORFE.SpectralDecomposition.ArpackEigensolver
)
    A, B = MORFE.FullOrderModel.linear_first_order_matrices(model)
    FOM = size(model.linear_terms[1], 1)
    ORD = length(model.linear_terms) - 1
    if solver.nev === nothing
        solver.nev = FOM * ORD
        (values, vectors) = eigs(A, B, which = :SM)
    else
        (values, vectors) = eigs(A, B, nev = solver.nev, which = :SM)
    end
    num_eigenvals = length(values)
    reshaped_eigenvectors = reshape(vectors, FOM, ORD, num_eigenvals)
    solver.eigenvalues = values
    return values, reshaped_eigenvectors
end

# ── ArpackEigensolver.solve_left ───────────────────────────────────────────────
# Uses per-eigenvalue sigma-shifts — NOT a simple eigs(A', B'; which=:SM).

function MORFE.SpectralDecomposition.eigensolve_left(
        model::MORFE.FullOrderModel.NthOrderModel,
        solver::MORFE.SpectralDecomposition.ArpackEigensolver
)
    A, B = MORFE.FullOrderModel.linear_first_order_matrices(model)
    A_c = complex.(A)
    B_c = complex.(B)
    A_adjoint = A_c'
    B_adjoint = B_c'
    @assert solver.nev == length(solver.eigenvalues)
    FOM = size(model.linear_terms[1], 1)
    ORD = length(model.linear_terms) - 1
    left_eigenvectors = Array{ComplexF64}(undef, FOM, ORD, solver.nev)
    eigenvalues = Vector{ComplexF64}(undef, solver.nev)
    for i in 1:(solver.nev)
        values, vectors = eigs(
            A_adjoint, B_adjoint,
            sigma = conj(solver.eigenvalues[i]),
            which = :LM, nev = 1, ncv = 30
        )
        left_eigenvectors[:, :, i] = reshape(vectors[:, 1], FOM, ORD)
        eigenvalues[i] = conj(values[1])
    end
    return eigenvalues, left_eigenvectors
end

# ── Shift-invert at σ = 0 for the structural pencil (K, M) ────────────────────────

"""
	_structural_eigs(stiffness, mass, nev) -> (ω², ϕ, ...)

The `nev` eigenpairs of `K ϕ = ω² M ϕ` nearest `σ = 0`, by ARPACK shift-invert, solved as
the pencil `(−K) ϕ = ω² (−M) ϕ`, which has the same eigenpairs.

For a generalised problem with a shift, Arpack transforms explicitly to the standard
problem with operator `(σB − A)⁻¹ B` and factorises `σB − A` with `factorize`. For
`(A, B) = (K, M)` that matrix is `−K`, negative definite: an exactly symmetric `K` then
makes `factorize` fail its Cholesky attempt and fall back to CHOLMOD's simplicial `LDLᵀ`
without pivoting (on a 146,421-DoF beam: 49 s instead of 6.5 s, and the first eigenvalue
1.4e-7 away from its own Rayleigh quotient instead of 1e-10). For `(−K, −M)` the operator
`(σ(−M) + K)⁻¹ (−M) = −K⁻¹M` is the same, so is every Arnoldi step, but the factorised
matrix is `K`: positive definite, so Cholesky. A non-symmetric `K` is factorised by LU
either way, and the result is bitwise identical to `eigs(K, M; sigma = 0)`. No assumption
on `M` is added.
"""
function _structural_eigs(stiffness, mass, nev)
    return eigs(-stiffness, -mass; nev, which = :LM, sigma = 0.0, check = 1)
end

# ── StructureModalDampingEigensolver.solve(mass, stiffness, solver) ────────────
# The thin wrapper solve(model, solver) stays in core and delegates here.

function MORFE.SpectralDecomposition.eigensolve(
        mass::AbstractMatrix{T},
        stiffness::AbstractMatrix{T},
        solver::MORFE.SpectralDecomposition.StructureModalDampingEigensolver
) where {T}
    ω2, ϕ = _structural_eigs(stiffness, mass, solver.nev)
    any(x -> abs(imag(x)) > 1e-12 * abs(real(x)), ω2) && error("Eigenvalues not real.")
    # Shift-invert returns the nev eigenvalues nearest σ = 0 without promising their
    # order; sort them so that mode k is the k-th lowest frequency.
    idx = sortperm(real.(ω2))
    ω2 = real.(ω2[idx])
    ϕ = real.(ϕ[:, idx])

    FOM = size(ϕ, 1)
    CT = Complex{T}
    λ = zeros(CT, solver.nev * 2)
    eigenvectors = Array{CT}(undef, FOM, 2, solver.nev * 2)

    for i in 1:(solver.nev)
        ω2i = ω2[i]
        real_part = -0.5 * (solver.α + solver.β * ω2i)
        discriminant = real_part^2 - ω2i
        if discriminant < 0
            imag_part = sqrt(-discriminant)
            λ[2 * i - 1] = complex(real_part, imag_part)
            λ[2 * i] = complex(real_part, -imag_part)
        else
            delta = sqrt(discriminant)
            λ[2 * i - 1] = complex(real_part + delta, 0.0)
            λ[2 * i] = complex(real_part - delta, 0.0)
        end

        ϕ_i = view(ϕ, :, i)
        norm_sq = dot(ϕ_i, mass, ϕ_i)
        ϕ_i ./= sqrt(norm_sq)

        eigenvectors[:, 1, 2i - 1] .= ϕ_i
        eigenvectors[:, 1, 2i] .= ϕ_i
        eigenvectors[:, 2, 2i - 1] .= λ[2i - 1] * ϕ_i
        eigenvectors[:, 2, 2i] .= λ[2i] * ϕ_i
    end
    return λ, eigenvectors
end

end # module MORFEArpackExt
