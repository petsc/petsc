# Changes: Development

% STYLE GUIDELINES:
% * Capitalize sentences
% * Use imperative, e.g., Add, Improve, Change, etc.
% * Don't use a period (.) at the end of entries
% * If multiple sentences are needed, use a period or semicolon to divide sentences, but not at the end of the final sentence
% * Do not put blank lines between entries within a section; keep the blank lines that surround the section rubrics

```{rubric} General:
```

- Change the test harness to generate one test and make target, named with the subtest letter or loop values, for each `mpiexec` invocation of a `testset` subtest or `{{...}}` loop value
- Add the `sequential` test harness keyword to run the subtests of a testset in order in one run directory
- Remove the IRIX, Solaris, SunOS 4, and IBM RS6000 floating point trap implementations and their configure checks
- Remove the `xldb` debugger option

```{rubric} Configure/Build:
```

- Change `--download-sundials` to install SUNDIALS 7.9, which requires shared libraries, and remove `--download-sundials2`, which installed SUNDIALS 2.5
- Add `--download-cudss` and `--with-cudss-dir` configure options to support the NVIDIA cuDSS GPU-accelerated sparse direct solver library
- Add `--download-cutest` and `--download-sifdecode` for the CUTEst optimization testing environment and SIF problem decoder
- Add Meson package builds, `--download-meson`, and `--download-package-meson-arguments` for additional Meson setup arguments
- Add `--download-ninja` and `--with-ninja-exec` for the Ninja backend used by Meson package builds
- Add `--with-meson-exec` to select an existing Meson executable
- Add `--with-cmake-debug-find` to control whether `--debug-find` is passed to the CMake configure of downloaded packages; it is on by default and needs CMake 3.17 or newer
- Add `--with-sdl3` for the SDL3 and SDL3_ttf libraries used by `PETSC_DRAW_SDL3`; configure looks for them by default
- Change OpenMP target offload for CUDA/HIP to require `--with-openmp-target-offload` instead of being enabled automatically
- Build petsc4py, mpi4py, and slepc4py with `-O0` to shorten build time; the binding code is no longer optimized
- Fix `--with-shared-libraries=1` on Microsoft Windows with Intel ifx, where Fortran code failed to link
- Require HIP/ROCm 5.2.0 or later
- Remove the `PETSC_HAVE_CUDA_VERSION_11PLUS` configure macro; all supported CUDA versions are 11.4 or later
- Replace the prebuilt `win32fe.exe` used with Microsoft and Intel compilers on Microsoft Windows with a Python port that needs Cygwin `python3`; the `win32fe_*` wrapper names and options do not change. See `$PETSC_DIR/lib/petsc/bin/win32fe/python/README.md` for the changes from the C++ version
- With GNU compilers on Cygwin, application code that declares its own functions or variables with `PETSC_EXTERN` must now use `PETSC_EXTERN_EXPORT` when `PetscDLSym()` looks them up, or plain declarations between `EXTERN_C_BEGIN` and `EXTERN_C_END` for direct C/C++ references

```{rubric} Sys:
```

- Add `PETSC_DRAW_SDL3`, a `PetscDraw` graphics device implemented with the SDL3 and SDL3_ttf libraries, and `PetscDrawOpenSDL3()`; `PetscDrawSetFromOptions()` selects it by default when neither Microsoft Windows graphics nor X Windows is available
- Add `PETSC_TLS` to declare a variable thread-local when configured with `--with-threadsafety=1`
- Change `PetscObjectRegisterDestroy()` so that destroying a registered object directly, for example `PETSC_VIEWER_STDOUT_SELF` with `PetscViewerDestroy()`, generates an error
- Add `PETSC_EXTERN_EXPORT` to declare application-defined symbols with C linkage and export visibility for `PetscDLSym()`
- Maintain a separate `PetscStack` for each thread when configured with `--with-debugging=1 --with-threadsafety=1`
- Add topology-aware GPU binding using `hwloc`; Requires `hwloc` version 2.0 or later
- Change `PetscPopSignalHandler()` to restore the signal handlers that the matching `PetscPushSignalHandler()` replaced, including handlers installed before `PetscInitialize()`, instead of resetting the signals to their default action
- Add `PetscCommCreateNonempty()` and `PetscCommDestroyNonempty()` for external libraries, such as ParMETIS and PT-SCOTCH, that require every process of their communicator to own data
- Change `PETSC_PI`, `PETSC_PHI`, `PETSC_SQRT2`, `PETSC_E`, `PETSC_MAX_REAL`, `PETSC_REAL_MIN`, `PETSC_MACHINE_EPSILON`, `PETSC_SQRT_MACHINE_EPSILON`, and `PETSC_SMALL` from macros to `static const PetscReal` objects, `constexpr` in C++ so they can be used in constant expressions and device code, and likewise `PETSC_MIN_REAL`, `PETSC_INFINITY`, and `PETSC_NINFINITY` except in C with the Microsoft, Intel classic, and NVHPC compilers, where they remain macros
- Change `PETSC_REAL_MIN` in double precision from the largest subnormal value to `DBL_MIN`, its documented smallest positive normalized value
- Change `PETSC_SQRT_MACHINE_EPSILON` in double precision to the exactly representable `1.4901161193847656e-08`, one ulp below the previous value; finite-difference step sizes change accordingly
- Reduce the include dependencies of many public headers
- Several public headers now include only the corresponding `petsc*types.h` instead of the full API header: `petscdmproduct.h`,
  `petscdmredundant.h` and `petscspace.h` no longer provide the `DM` API, `petsctaolinesearch.h` no longer provides the `Tao` API,
  `petscdmda.h`, `petscfeceed.h` and `petscfvceed.h` no longer provide the `PetscFE`/`PetscFV` APIs, and `petsclayouthdf5.h` no
  longer provides the `IS` API; code that obtained those APIs through one of these headers must now include the API header as well
- `petscsys.h` no longer includes `petscpkg_version.h`; include it directly to use the `PETSC_PKG_*_VERSION_*()` macros
- `petscviewer.h`, `petscoptions.h`, `petsclog.h`, `petscstring.h`, `petsctime.h`, and `petscdevicetypes.h` no longer
  include `petscsys.h` (just include `petscsys.h` instead of these individual files), and `petscdstypes.h` no longer provides the `DMLabel` API
- `PetscCitationsList` is no longer declared in a public header; register citations with `PetscCitationsRegister()`
- Move the PETSc memory-management API (`PetscMalloc()`, `PetscFree()`, and related routines) into the new header `petscmem.h`; the API remains available through `petscsys.h`
- Move the `PetscPreLoad*` functionality into `petscpreload.h`
- Remove the `--with-serialize-functions` configure option and the associated function-pointer serialization feature (`PETSC_SERIALIZE_FUNCTIONS`)
- Remove `PetscDefaultCudaStream` and `PetscDefaultHipStream`; obtain the native stream from a concrete `PetscDeviceContext` with `PetscDeviceContextGetStreamHandle()` instead
- Remove `WaitForCUDA()` and `WaitForHIP()`; use `PetscDeviceContextSynchronize()` with an explicit context for stream synchronization, or `cudaDeviceSynchronize()`/`hipDeviceSynchronize()` when synchronization of the entire device is required
- Remove the compile-time options `PETSC_PREFER_DCOPY_FOR_MEMCPY`, `PETSC_PREFER_COPY_FOR_MEMCPY`, `PETSC_PREFER_FORTRAN_FORMEMCPY`, `PETSC_PREFER_ZERO_FOR_MEMZERO`, `PETSC_PREFER_FORTRAN_FOR_MEMZERO`, and `PETSC_PREFER_BZERO`; `PetscMemcpy()` now always calls `memcpy()` and `PetscMemzero()` always calls `memset()`
- Replace implicit `NULL` contexts with `PetscDeviceContextDefault` in device-context and device-memory APIs to retain default-stream selection, or pass an explicit context. Add `PetscDeviceContextGetDefaultContext()` and petsc4py `DeviceContext.getDefault()` to capture the default context for the current device. The cached default contexts are now named `default context N` with options prefix `default_context_N_`, instead of `null context N` and `null_context_N_`
- Reject `None` in petsc4py `DeviceContext.setCurrent()`, assignments to `DeviceContext.current`, and `DeviceContext.waitFor()`, and reject `None` entries in `DeviceContext.join()` lists. Use `DeviceContext.getDefault()` for the default-stream context; to restore a previous current context, save it with `DeviceContext.getCurrent()` and pass it to `DeviceContext.setCurrent()`
- Add an alignment argument before the output pointer to `PetscDeviceMalloc()` and `PetscDeviceCalloc()`; pass `PETSC_DECIDE` to retain inferred alignment, or a positive power of two to request stronger alignment
- Add `PetscDeviceContextDelay()` to queue a timed host callback for testing CUDA and HIP stream ordering
- Add `PetscModuloInt()`

```{rubric} Event Logging:
```

- Change the `CpuToGpu Count` and `GpuToCpu Count` columns of `-log_view` to report the maximum over the processes instead of the average, which rounded to 0 whenever the total number of copies was less than half the number of processes; the size columns remain averages

```{rubric} PetscViewer:
```

```{rubric} PetscDraw:
```

```{rubric} AO:
```

```{rubric} IS:
```

```{rubric} VecScatter / PetscSF:
```

- Prefer the native CUDA/HIP `PetscSF` backend when available so communication follows the current device context; retain Kokkos as a fallback and as an explicit choice with `-sf_backend kokkos`

```{rubric} PF:
```

```{rubric} Vec:
```

- Add a device implementation of `VecSqrtAbs()` for `VECKOKKOS`; previously it copied the vector to the host
- Add device implementations of `VecPointwiseMax()`, `VecPointwiseMin()`, and `VecPointwiseMaxAbs()` for `VECKOKKOS` when both input vectors are `VECKOKKOS`; previously they copied the vectors to the host
- Change `VecGetState()` to return a `VecState` and add `VecStateCompare()`, `VecStateCompareUpdate()`, and `VecStateInvalidate()`
- Make `VecStrideMin()` and `VecStrideMax()` propagate NaNs with the smallest global NaN index, handle IEEE infinities with empty ranks, and return the same value with or without an index
- Add `VecGetArrayAndMemTypeAsync()`, `VecGetArrayReadAndMemTypeAsync()`, and `VecGetArrayWriteAndMemTypeAsync()` to acquire vector storage for read/write, read-only, and write-only access, respectively, without waiting for CUDA and HIP transfers on the current device context
- Add `VecReplaceZeros()` to set every zero entry of a vector to a given value and optionally return the global number of entries replaced

```{rubric} PetscSection:
```

```{rubric} PetscPartitioner:
```

```{rubric} Mat:
```

- Add the `backend` algorithm for `MATMPIDENSE` transpose products to support device buffers in the distributed reduction and gather
- Inherit the row and column block sizes from the corresponding operand layouts for `MATPRODUCT_AB`, `MATPRODUCT_AtB`, and `MATPRODUCT_ABt`, including for a caller-supplied result
- Add `MATSOLVERCUDSS`, a sparse direct solver type backed by the NVIDIA cuDSS library, supporting LU and Cholesky factorization for sequential matrices on CUDA devices; registered for both `MATSEQAIJ` and `MATSEQAIJCUSPARSE`
- Add `MatDensePlaceArrayWithMemType()` and `MatDenseResetArrayWithMemType()` to borrow and restore dense matrix storage on the host or device
- Allow `NULL` in `MatDenseReplaceArrayWithMemType()` to release the current storage of the matrix
- Add device implementations of `MatNorm()` with `NORM_1`, `NORM_FROBENIUS`, and `NORM_INFINITY` for `MATAIJKOKKOS`; previously all norms copied the matrix values to the host
- Add `-mat_spd` to set `MAT_SPD` from the options database in `MatSetFromOptions()`
- Change `MatSetOption()` to error when a symmetry-related option contradicts an already known property
- Add support for `MatZeroRows()` and `MatZeroRowsColumns()` with a nonzero diagonal value on a `MATIS` whose local matrix does not implement `MatSetValues()`, such as `MATSHELL`
- Change `MatSetValuesCOO()` for `MATAIJ` and its device subtypes to generate an error when the nonzero pattern has changed since `MatSetPreallocationCOO()`, for example because `MatSetValues()` inserted a new nonzero; values were previously written into wrong locations in such a sequence of events
- Change `MatAXPY()` with `DIFFERENT_NONZERO_PATTERN` for `MATSEQAIJ` and `MATMPIAIJ` to add in place when the nonzeros of `X` are a subset of those of `Y`, keeping the nonzero pattern and nonzero state of `Y`, as well as the options that survive assembly, such as `MAT_SYMMETRY_ETERNAL`
- Add `MatGetRowSumAbs()` for `MATHYPRE`, on the host and the device, and device implementations of `MatGetRowSumAbs()` for `MATAIJCUSPARSE`, `MATAIJHIPSPARSE`, and `MATAIJKOKKOS`; previously the AIJ device types copied the matrix values to the host
- Change `MatSetRandom()` to no longer assemble at the interface; `MATOP_SETRANDOM` implementations must leave the matrix assembled with increased state
- Change `MatCreateSubMatricesMPI()` to return parallel submatrices of the same `MATAIJ` subtype as the input matrix, for example `MATAIJCUSPARSE`, instead of always `MATMPIAIJ`
- Add `MatCreateSubMatricesMPI()` support for `MATMPIBAIJ` and `MATMPISBAIJ`
- Add `MatPermute()` support for `MATMPISBAIJ`
- Add device support for `MATPRODUCT_AtB` with a `MATMPIAIJCUSPARSE`, `MATMPIAIJHIPSPARSE`, or `MATMPIAIJKOKKOS` matrix and a `MATMPIDENSECUDA` or `MATMPIDENSEHIP` matrix, also with `-matproduct_batch_size`; previously a `MATMAIJ` product copied the dense matrices to the host
- Change `MATPRODUCT_AtB` of a `MATDIAGONAL` matrix and a `MATDENSECUDA` or `MATDENSEHIP` matrix to scale the rows on the device; previously it looped `MatMultTranspose()` over the columns
- Make `MatKAIJGetS()`, `MatKAIJGetT()`, `MatKAIJRestoreS()`, and `MatKAIJRestoreT()` logically collective, so every process must call them
- Add `MatCreateKAIJAB()`, `MatKAIJSetB()`, and `MatKAIJGetB()` for a `MATKAIJ` matrix of the form $(A \otimes T) + (B \otimes S)$
- Deprecate `MatKAIJGetAIJ()` and `MatKAIJSetAIJ()` in favor of `MatKAIJGetA()` and `MatKAIJSetA()`
- Add `MatFactorGetOrdering()` and petsc4py `Mat.getFactorOrdering()` to get the ordering of a factorization after the symbolic phase; currently only `MATSOLVERMUMPS` provides it
- Change `MatLUFactorSymbolic()` and `MatCholeskyFactorSymbolic()` with `MATSOLVERMUMPS` to use an external ordering on one MPI process, to error when the ordering is given in parallel, to turn off block compression (`-mat_mumps_icntl_15`) when it uses the ordering, and to ignore the ordering when a Schur complement is requested
- Allow `MatShellSetOperation()` to remove multiplication and diagonal extraction operations by passing `NULL`
- Reset the recorded step count in `MatMFFDSetHHistory()` without changing the last step returned by `MatMFFDGetH()`
- Retain a reference to the function value vector supplied to `MatMFFDSetBase()` until the next base update or matrix destruction
- Require a finite, nonzero differencing parameter in `MATMFFD` products. With `-mat_mffd_complex true`, also require a real parameter and skip `MatMFFDCheckPositivity()`
- Report an error in `MatMFFDCheckPositivity()` when no nonzero step preserves nonnegativity in the proposed direction
- Deprecate `MatMFFDDSSetUmin()` and `-mat_mffd_umin` in favor of `MatMFFDDSSetUtypical()` and `-mat_mffd_utypical`
- Change the default component scale for `MATMFFD_DS` from `1.e-6` to `1.0` to avoid excessively small steps for nearly orthogonal directions. Use `-mat_mffd_utypical 1.e-6` to restore the previous component scale
- Require the base point and optional function value in `MatMFFDSetBase()` to have the matrix column and row layouts, respectively
- Make `MatMFFDSetFunctioni()` collective and require congruent row, column, and diagonal vector layouts for `MATMFFD` diagonal extraction
- Allow `MatMFFDSetFunctioni()` to remove the component function and disable diagonal extraction by passing `NULL`
- Add `MatMFFDStencil`, `MatMFFDSetStencil()`, and `-mat_mffd_stencil centered` for second-order centered products with `MATMFFD_WP` and real scalars
- Add `MatMFFDSetVariableScale()` to specify a typical magnitude for each variable in `MATMFFD_DS`
- Add `MatMFFDGetHHistory()` to retrieve the array of recorded differencing steps and the number of valid entries
- Allow `MatMFFDSetFunction()` to clear the differencing function by passing `NULL`
- Deprecate `-mat_superlu_ilu_droprull` in favor of `-mat_superlu_ilu_droprule` for `MATSOLVERSUPERLU`

```{rubric} MatCoarsen:
```

```{rubric} PC:
```

- Add `PCHPDDMSetScaling()` to supply a diagonal scaling `Vec` for the deflation space set with `PCHPDDMSetDeflationMat()`. If the fine level is a `PCASM`, its default `PCASMType` is set to `PC_ASM_WEIGHTED`, in which case the scaling is forwarded accordingly
- Change interface to `PCPatchSetDiscretisationInfo()` to address subspace DoFs using `IS`s instead of with offsets and block sizes
- Deprecate `-pc_turn_off_second_balancing` in favor of `-pc_nn_turn_off_second_balancing` for `PCNN`
- Change the `PCNN` options `-pc_is_damp_fixed` and `-pc_is_set_damping_factor_floating` to take a positive shift amount as their value
- Add `PCGASMSetSubMatType()`, `PCGASMGetSubMatType()`, and `-pc_gasm_sub_mat_type` to select the matrix type of `PCGASM` subdomain solves
- Report `KSP_DIVERGED_PC_FAILED` by default when `PCVPBJACOBI` detects a zero pivot, except for `MATAIJKOKKOS` matrices

```{rubric} KSP:
```

- Add `KSPGMRESSetVectorAllocationSize()` to indicate how many additional vectors are allocated each time more restart vectors are allocated for GMRES implementations
- Add `KSPCGTRNormType`, `KSPCGSetTRNormType()`, and `KSPCGGetTRNormType()` to select the trust-region norm in `KSPCG`, `KSPSTCG`, `KSPNASH`, and `KSPGLTR`
- Deprecate `KSPCGGetNormD()` in favor of `KSPCGGetTRSolutionNorm()` and `-ksp_cg_dtype` in favor of `-ksp_cg_tr_norm_type`
- Implement `KSPSTCG` as a specialization of `KSPCG`, sharing trust-region norms, feasible Euclidean initial guesses, and objective targets
- Add `-ksp_cg_radius radius` and `KSPCGGetTRSolutionNorm()` support to `KSPCG`
- Add `KSPBuildSolutionFlexibleDefault()` for use by flexible `KSPType` implementations as their `buildsolution` operation
- Deprecate `-recompute_w` in favor of `-ksp_pipeprcg_recompute_w` for `KSPPIPEPRCG`
- Change `-ksp_gmres_preallocate` to a flag that takes no value. `-ksp_gmres_preallocate false` now preallocates the Krylov vectors instead of raising an error

```{rubric} SNES:
```

- Stop grid sequencing in `SNESSolve()` when `DMRefine()` does not refine the `DM`, instead of raising an error
- Change the solution array argument of `DMDASNESFunctionFn`, `DMDASNESJacobianFn`, and `DMDASNESObjectiveFn` from `void *` to `const void *`. Declare this argument `const` in callbacks passed without a cast to `DMDASNESSetFunctionLocal()`, `DMDASNESSetJacobianLocal()`, `DMDASNESSetObjectiveLocal()`, or `DMDASNESSetPicardLocal()`
- Make `SNESSetUp()` error if the `SNESType` cannot use the nonlinear preconditioner set with `SNESSetNPC()` or `SNESGetNPC()`
- Change `SNESApplyNPC()` to error if no nonlinear preconditioner is set
- Make `SNESNEWTONTR` error in `SNESSetUp()` with `PC_LEFT` nonlinear preconditioning
- Add `SNESComputeJacobianConstant()`
- Change `SNESApplyNPC()` to set `SNES_DIVERGED_INNER` on the outer `SNES` if the inner solve fails
- Treat `SNES_DIVERGED_TR_DELTA` from a nonlinear preconditioner or inner solve as a failure, as for other divergence reasons except `SNES_DIVERGED_MAX_IT`
- Remove the redundant nonlinear preconditioner solve at each iteration of `SNESNRICHARDSON` with `SNES_FUNCTION_PRECONDITIONED`
- Change interface to `SNESPatchSetDiscretisationInfo()` to address subspace DoFs using `IS`s instead of with offsets and block sizes
- Add `SNESNeedsFunctionNorm()` to determine from the `SNESNormSchedule` if the function norm must be computed at an iteration
- Use $-1$ for a norm that was not computed, for example with a `SNESNormSchedule` other than `SNES_NORM_ALWAYS`, in the norm passed to the monitors, the convergence history, and the values returned by `SNESGetFunctionNorm()`, `SNESGetSolutionNorm()`, `SNESGetUpdateNorm()`, and `SNESLineSearchGetNorms()`. Previously these could, in error, hold a norm from an earlier iterate
- Change `SNESMonitorDefault()`, `SNESMonitorRatio()`, `SNESMonitorRange()`, `SNESMonitorDefaultField()`, and `SNESMonitorFields()` to print that the function norm was not computed at iterations where it was not computed, and `SNESMonitorLGRange()` to skip those iterations
- Make `SNESNRICHARDSON` support all `SNESNormSchedule` values
- Add `SNESNGMRESSetAdaptive()`, `SNESNGMRESGetAdaptive()`, `SNESNGMRESSetAdaptiveParameters()`, and `SNESNGMRESGetAdaptiveParameters()`, as well as the options `-snes_ngmres_adaptive`, `-snes_ngmres_adaptive_m`, and `-snes_ngmres_adaptive_tol`, to grow the window of stored solutions of `SNESNGMRES` when the least-squares problem predicts the residual reduction

```{rubric} SNESLineSearch:
```

- Deprecate `SNESLineSearchSetComputeNorms()` and `-snes_linesearch_norms`, which now have no effect. Use `SNESSetNormSchedule()` or `-snes_norm_schedule` instead, which `SNESNEWTONLS` and `SNESNRICHARDSON` pass on to the line search

```{rubric} TS:
```

- Add `TSSetMassMatrix()`, `TSGetMassMatrix()`, `TSSetMassMatrixContextDestroy()`, `TSComputeMassMatrix()`, `TSHasMassMatrix()`, `TSSetMassMatrixConstant()`, `TSGetMassMatrixConstant()`, `TSMassMatrixFn`, `DMTSSetMassMatrix()`, `DMTSGetMassMatrix()`, and `DMTSSetMassMatrixContextDestroy()` to supply the mass matrix $\partial F/\partial \dot U$ of a DAE
- Add `TSIRK` support for DAEs with a mass matrix
- Remove `TSSUNDIALS` and all associated `TSSundials*` functions and `SUNDIALS_*` enum values, which used SUNDIALS 2.5; use `TSCVODEBDF` or `TSCVODEADAMS`
- Add `TSCVODEBDF` and `TSCVODEADAMS` for the SUNDIALS 7.9 CVODE BDF and Adams integrators
- Add `TSCVodeSetOrder()` and `TSCVodeGetOrder()`
- Add `TSCVodeSetConstraints()` and `TSCVodeGetConstraints()`

```{rubric} TAO:
```

- Add support for CUTEst unconstrained problems in TAO tutorials and tests
- Map `TAOSNES` convergence and divergence reasons with the public `TaoConvergedReasonFromSNES()`, and add `TaoSNESGetSNES()` to access the underlying solver
- Deprecate `-ssls_delta` and `-ssls_rho` in favor of `-tao_ssls_delta` and `-tao_ssls_rho` for `TAOSSILS`, `TAOSSFLS`, `TAOASILS`, and `TAOASFLS`

```{rubric} TaoTerm:
```

```{rubric} PetscRegressor:
```

```{rubric} PetscDA:
```

```{rubric} DM:
```

- Change `DMComputeL2GradientDiff()` to compare the full gradient when the direction `n` is `NULL`, and to insert the essential boundary values like `DMComputeL2Diff()`. With `n` equal to `NULL`, each function in `funcs` must return the full gradient, and the `DM` must not have a basis transform
- Add a parameter argument to `DMPolytopeMatchOrientation()`, `DMPolytopeMatchVertexOrientation()`, `DMPolytopeGetOrientation()`, and `DMPolytopeGetVertexOrientation()`. Pass the cone size for `DM_POLYTOPE_NGON` and `PETSC_DECIDE` for other cell types
- Add `DMPolytopeTypeIsParameterized()`, `DMPolytopeTypeParameterizedGetArrangement()`, `DMPolytopeTypeParameterizedGetVertexArrangement()`, `DMPolytopeTypeParameterizedGetConeSize()`, `DMPolytopeTypeParameterizedGetNumVertices()`, `DMPolytopeTypeParameterizedGetNumArrangements()`, `DMPolytopeTypeParameterizedComposeOrientation()`, and `DMPolytopeTypeParameterizedComposeOrientationInv()` for parameterized cell types
- Allow `DMAddBoundary()` to add natural boundary conditions after the local section exists, for example on a sub-DM from `DMCreateSubDM()`
- Add `DMLabelGetValues()` and `DMLabelSetValues()` to get and set the values of a contiguous range of points
- Change `DMP4EST` and `DMP8EST` to no longer create the internal label `_forest_base_subpoint_map`

```{rubric} DMSwarm:
```

```{rubric} DMPlex:
```

- Add `DM_POLYTOPE_NGON` for polygonal cells
- Add `DMPlexGetPolytopeParameterizations()` and `DMPlexRestorePolytopeParameterizations()`
- Add `-dm_plex_cell_ngon_sides` to set the number of sides of a `DM_POLYTOPE_NGON` reference cell
- Change `DMPlexComputeCellTypes()` to infer `DM_POLYTOPE_NGON` for 2D cells with more than 4 vertices or edges
- Add `DM_POLYTOPE_NGON` support to `DMPlexComputeCellGeometryFVM()`
- Allow zero thickness in `DMPlexExtrude()`, `DMPlexTransformExtrudeSetThickness()`, and `DMPlexTransformExtrudeSetThicknesses()`. Pass `PETSC_DETERMINE`, not 0, to `DMPlexExtrude()` for the default thickness

```{rubric} FE/FV:
```

```{rubric} DMNetwork:
```

```{rubric} DMStag:
```

```{rubric} DT:
```

- Change `PetscDSUpdateBoundaryLabels()` to also move the weak form keys of each boundary to the new `DMLabel`
- Add `PetscQuadratureGetPermutations()` to allow caching of permutations

```{rubric} Fortran:
```

- `PETSC_PI`, `PETSC_MAX_REAL`, `PETSC_MIN_REAL`, `PETSC_MACHINE_EPSILON`, `PETSC_SQRT_MACHINE_EPSILON`, `PETSC_INFINITY`, and `PETSC_NINFINITY` are now `parameter` constants and can be used in constant expressions
- Add `PETSC_PHI`, `PETSC_SQRT2`, and `PETSC_E`
- `PETSC_SMALL` is now `protected` and cannot be modified by user code
