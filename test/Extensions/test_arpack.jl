using Arpack
using LinearMaps

@testset "generalised eigenpairs" begin
    A = Diagonal(ComplexF64[1, 2, 3, 4, 5, 6])
    B = Diagonal(ComplexF64[1, 1, 2, 2, 1, 1])

    unshifted = generalised_eigenpairs(A, B; nev = 2, which = :LM,
        sort_largest_real = true)
    @test unshifted.nconv == 2
    @test sort(real.(unshifted.values)) ≈ [5.0, 6.0]
    for i in eachindex(unshifted.values)
        @test norm((A - unshifted.values[i] * B) * unshifted.vectors[:, i]) < 1e-8
    end

    shifted = generalised_eigenpairs(A, B; nev = 2, shift = 1.6 + 0im)
    @test shifted.nconv == 2
    @test sort(real.(shifted.values)) ≈ [1.5, 2.0] atol=1e-8
    @test_throws AssertionError generalised_eigenpairs(A, B[1:5, 1:5]; nev = 2)
end

@testset "Arpack right and left modes" begin
    n = 18
    K = spdiagm(0 => collect(1.0:n))
    C = spdiagm(0 => fill(0.08, n))
    M = spdiagm(0 => ones(n))
    model = NthOrderModel((K, C, M))
    solver = ArpackEigensolver(2)
    λ, Y = eigensolve(model, solver)
    λl, X = eigensolve_left(model, solver)
    A, B = linear_first_order_matrices(model)
    @test size(Y) == size(X) == (n, 2, 2)
    @test sort(λl; by = abs) ≈ sort(λ; by = abs) rtol=1e-7
    for i in eachindex(λ)
        @test norm((A - λ[i] * B) * vec(Y[:, :, i])) < 1e-7
        @test norm(vec(X[:, :, i])' * (A - λl[i] * B)) < 1e-7
    end
end

@testset "structural modal damping" begin
    M = spdiagm(0 => ones(5))
    K = spdiagm(0 => [1.0, 4.0, 9.0, 16.0, 25.0])
    under = StructureModalDampingEigensolver(2, 0.02, 0.01)
    λu, Yu = eigensolve(M, K, under)
    @test size(Yu) == (5, 2, 4)
    @test all(imag.(λu[1:2:end]) .> 0)
    @test λu[2:2:end] ≈ conj.(λu[1:2:end])

    over = StructureModalDampingEigensolver(1, 4.0, 0.0)
    λo, _ = eigensolve(M, K, over)
    @test all(iszero, imag.(λo))

    # Sorted by frequency whatever order the stiffness entries come in, and each
    # mode shape follows its eigenvalue: ω = 1, 2, 3 live at entries 3, 5, 2.
    Kp = spdiagm(0 => [25.0, 9.0, 1.0, 16.0, 4.0])
    λp, Yp = eigensolve(M, Kp, StructureModalDampingEigensolver(3, 0.0, 0.0))
    @test abs.(λp[1:2:end]) ≈ [1.0, 2.0, 3.0]
    @test [argmax(abs.(Yp[:, 1, 2k - 1])) for k in 1:3] == [3, 5, 2]

    C = under.α * M + under.β * K
    ep = spectrum(NthOrderModel((K, C, M)), under; sorter! = (args...) -> nothing)
    @test size(ep.left_eigenmodes_orders) == size(ep.eigenmodes)

    # An exactly symmetric, coupled pair (a spring chain with a lumped mass) against the
    # dense generalised eigenproblem. The shift-invert factorises K itself, positive
    # definite, so its Cholesky applies (see `eigensolve` in MORFEArpackExt).
    n = 40
    chain = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1))
    lumped = spdiagm(0 => [1.0 + 0.1k for k in 1:n])
    @test issymmetric(chain) && issymmetric(lumped)
    λc, Yc = eigensolve(lumped, chain, StructureModalDampingEigensolver(4, 0.0, 0.0))
    ω_dense = sqrt.(eigen(Symmetric(Matrix(chain)), Symmetric(Matrix(lumped))).values[1:4])
    @test abs.(λc[1:2:end]) ≈ ω_dense rtol=1e-10
    for k in 1:4
        φ = real.(Yc[:, 1, 2k - 1])
        @test norm(chain * φ - ω_dense[k]^2 * (lumped * φ)) <= 1e-8 * norm(chain * φ)
    end

    # A non-symmetric stiffness with real spectrum (off-diagonal products positive, diagonal
    # large enough to keep it positive definite) takes the LU path, as before the negated
    # pencil was introduced.
    lopsided = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.1, n), 1 => fill(-1.02, n - 1))
    @test !issymmetric(lopsided)
    @test minimum(real.(eigvals(Matrix(lopsided), Matrix(lumped)))) > 0
    λl, _ = eigensolve(lumped, lopsided, StructureModalDampingEigensolver(4, 0.0, 0.0))
    ω_lopsided = sqrt.(sort(real.(eigvals(Matrix(lopsided), Matrix(lumped))))[1:4])
    @test abs.(λl[1:2:end]) ≈ ω_lopsided rtol=1e-10
end
