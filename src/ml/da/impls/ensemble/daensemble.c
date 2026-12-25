#include <petscda.h>
#include <petsc/private/daimpl.h>
#include <petscblaslapack.h>
#include <petsc/private/daensembleimpl.h>

/*
     Code that is shared by PETSCDALETKF (and any future ensemble methods).

*/
/*  T-Matrix Factorization and Application Methods [Alg 6.4 line 7] */

/*
   Tolerance for matrix square root verification in debug mode
   Use a more relaxed tolerance to account for accumulated floating-point errors
   in multiple matrix operations (Y^T * T * Y involves 3 matrix multiplications).
   A tolerance of 1e-2 (1%) is reasonable for numerical verification. */
#define MATRIX_SQRT_TOLERANCE_FACTOR 1.0e-2

/*
  PetscDAEnsembleTFactorFromGram - Build (or refresh) en->I_StS from a host m x m gram buffer
  (column-major), shift by 1/inflation, and run the eigendecomposition.

  Contract: the caller supplies gram_host = S^T S, where S already contains the 1/sqrt(m-1)
  normalization. This routine adds the (1/inflation) I shift and computes the eigendecomposition,
  so en->I_StS = (1/inflation) I + S^T S on return.

  The matrix lives on PETSC_COMM_SELF so the caller is responsible for any cross-rank reduction
  on gram_host before calling.
*/
PETSC_INTERN PetscErrorCode PetscDAEnsembleTFactorFromGram(PetscDA da, PetscInt m, const PetscScalar *gram_host)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  PetscScalar      *dst;

  PetscFunctionBegin;
  if (en->I_StS != NULL) {
    PetscInt rows, cols;
    PetscCall(MatGetSize(en->I_StS, &rows, &cols));
    if (rows != m || cols != m) {
      PetscCall(MatDestroy(&en->I_StS));
      PetscCall(MatDestroy(&en->V));
      PetscCall(VecDestroy(&en->sqrt_eigen_vals));
    }
  }
  if (en->I_StS == NULL) PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, m, m, NULL, &en->I_StS));
  PetscCall(MatDenseGetArrayWrite(en->I_StS, &dst));
  PetscCall(PetscArraycpy(dst, gram_host, (size_t)m * m));
  PetscCall(MatDenseRestoreArrayWrite(en->I_StS, &dst));
  PetscCall(MatShift(en->I_StS, 1.0 / en->inflation));
  PetscCall(PetscDAEnsembleTFactor_Eigen(da));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  PetscDAEnsembleTFactor_Eigen - Compute the symmetric eigendecomposition of the m x m matrix
  held in en->I_StS (the user pre-shifted it by 1/inflation). On return, en->V holds the
  eigenvectors and en->sqrt_eigen_vals holds the eigenvalues (the elementwise sqrt is taken
  later by PetscDAEnsembleApplySqrtTInverse_Eigen()).
*/
PETSC_INTERN PetscErrorCode PetscDAEnsembleTFactor_Eigen(PetscDA da)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  PetscBLASInt      n, lda, lwork;
  PetscScalar      *a_array, *work, *eig_array;
  PetscInt          m_V, N_V;
#if PetscDefined(USE_COMPLEX)
  PetscReal *rwork = NULL;
#endif

  PetscFunctionBegin;
  /* Initialize or update V matrix */
  if (en->V == NULL) PetscCall(MatDuplicate(en->I_StS, MAT_COPY_VALUES, &en->V));
  else PetscCall(MatCopy(en->I_StS, en->V, SAME_NONZERO_PATTERN));

  /* Initialize or update eigenvalue vector */
  if (en->sqrt_eigen_vals == NULL) PetscCall(MatCreateVecs(en->I_StS, &en->sqrt_eigen_vals, NULL));

  /* Get matrix dimensions */
  PetscCall(MatGetSize(en->V, &m_V, &N_V));
  PetscCheck(m_V == N_V, PetscObjectComm((PetscObject)en->V), PETSC_ERR_ARG_WRONG, "Matrix must be square");
  PetscCall(PetscBLASIntCast(N_V, &n));
  lda = n;

  /* Get arrays */
  PetscCall(MatDenseGetArrayWrite(en->V, &a_array));
  PetscCall(VecGetArrayWrite(en->sqrt_eigen_vals, &eig_array));

  /* Query optimal workspace size */
  lwork = -1;
  PetscCall(PetscMalloc1(1, &work));
#if PetscDefined(USE_COMPLEX)
  PetscCall(PetscMalloc1(PetscMax(1, 3 * n - 2), &rwork));
  PetscCallLAPACKInfo("LAPACKsyev", LAPACKsyev_("V", "U", &n, a_array, &lda, (PetscReal *)eig_array, work, &lwork, rwork, &info));
#else
  PetscCallLAPACKInfo("LAPACKsyev", LAPACKsyev_("V", "U", &n, a_array, &lda, eig_array, work, &lwork, &info));
#endif

  /* Allocate workspace. LAPACK returns the optimal lwork as a double-valued integer in work[0];
     wrap with PetscCeilReal before narrowing so a 1-ulp shrink (some LAPACK builds return
     e.g. 2591.999...) cannot under-allocate. PetscBLASIntCast then checks the int range. */
  PetscCall(PetscBLASIntCast((PetscInt)PetscCeilReal(PetscRealPart(work[0])), &lwork));
  PetscCall(PetscFree(work));
  PetscCall(PetscMalloc1(lwork, &work));

  /* Compute eigendecomposition */
#if PetscDefined(USE_COMPLEX)
  PetscCallLAPACKInfo("LAPACKsyev", LAPACKsyev_("V", "U", &n, a_array, &lda, (PetscReal *)eig_array, work, &lwork, rwork, &info));
  PetscCall(PetscFree(rwork));
#else
  PetscCallLAPACKInfo("LAPACKsyev", LAPACKsyev_("V", "U", &n, a_array, &lda, eig_array, work, &lwork, &info));
#endif

  /* Cleanup */
  PetscCall(PetscFree(work));
  PetscCall(VecRestoreArrayWrite(en->sqrt_eigen_vals, &eig_array));
  PetscCall(MatDenseRestoreArrayWrite(en->V, &a_array));

  /* T = (1/rho)*I + S^T*S is SPD by construction (rho > 0, S^T*S is PSD), so a strongly negative
     eigenvalue means the decomposition went wrong upstream. Catch in debug builds before
     VecSqrtAbs() rewrites the sign and the analysis silently uses garbage T^{-1/2}. The tolerance
     is sqrt(eps_machine)*||T||_F so the test scales with both working precision and problem
     magnitude; this is far tighter than MATRIX_SQRT_TOLERANCE_FACTOR (used downstream for
     matrix-reconstruction verification) because we are checking a sign error, not the
     accuracy of an O(eps)-noisy reconstruction. */
  if (PetscDefined(USE_DEBUG)) {
    PetscReal lambda_min, norm_T, tol;

    PetscCall(VecMin(en->sqrt_eigen_vals, NULL, &lambda_min));
    PetscCall(MatNorm(en->I_StS, NORM_FROBENIUS, &norm_T));
    tol = PetscSqrtReal(PETSC_MACHINE_EPSILON) * norm_T;
    PetscCheck(lambda_min >= -tol, PetscObjectComm((PetscObject)da), PETSC_ERR_PLIB, "T = (1/rho)I + S^T*S has eigenvalue %g; expected >= -%g (sqrt(eps)*||T||, ||T|| = %g)", (double)lambda_min, (double)tol, (double)norm_T);
  }

  /* Compute sqrt(eigenvalues) */
  PetscCall(VecSqrtAbs(en->sqrt_eigen_vals));

  /* Debug verification: Ensure V * D * V^T == T */
  if (PetscDefined(USE_DEBUG)) {
    PetscReal norm_T, norm_diff, relative_error;
    Mat       V_D, VDVt;

    /* Compute D * V^T by scaling rows */
    PetscCall(MatDuplicate(en->V, MAT_COPY_VALUES, &V_D));

    /* Restore D for verification (since sqrt_eigen_vals currently holds sqrt(D)) */
    PetscCall(VecPointwiseMult(en->sqrt_eigen_vals, en->sqrt_eigen_vals, en->sqrt_eigen_vals));

    PetscCall(MatDiagonalScale(V_D, NULL, en->sqrt_eigen_vals));

    /* Compute V * D * V^T */
    PetscCall(MatMatTransposeMult(V_D, en->V, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &VDVt));

    /* Compute ||V*D*V^T - T|| / ||T|| */
    PetscCall(MatAXPY(VDVt, -1.0, en->I_StS, SAME_NONZERO_PATTERN));
    PetscCall(MatNorm(en->I_StS, NORM_FROBENIUS, &norm_T));
    PetscCall(MatNorm(VDVt, NORM_FROBENIUS, &norm_diff));

    PetscCheck(norm_T > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_PLIB, "T = 0");
    relative_error = norm_diff / norm_T;
    PetscCheck(relative_error < MATRIX_SQRT_TOLERANCE_FACTOR, PetscObjectComm((PetscObject)da), PETSC_ERR_PLIB, "Eigendecomposition verification failed: ||V*D*V^T - T||/||T|| = %g", (double)relative_error);

    /* Restore sqrt(D) back to sqrt_eigen_vals */
    PetscCall(VecSqrtAbs(en->sqrt_eigen_vals));

    /* Cleanup debug matrices */
    PetscCall(MatDestroy(&V_D));
    PetscCall(MatDestroy(&VDVt));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleTFactor - Compute and store factorization of T matrix

  Collective

  Input Parameters:
+ da - the `PetscDA` context
- S  - normalized innovation matrix (obs_size x m)

  Level: advanced

  Notes:
  This function computes $T = (1/\rho) I + S^T S$ (where $\rho$ is the inflation factor set via
  `PetscDAEnsembleSetInflation()`) and stores its symmetric eigendecomposition, i.e. eigenvectors
  $V$ and eigenvalues $D$ such that $T = V D V^T$.

  The implementation uses matrix reuse (`MAT_REUSE_MATRIX`) to minimize memory allocation
  overhead when the ensemble size remains constant across analysis cycles.

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleApplyTInverse()`, `PetscDAEnsembleApplySqrtTInverse()`
@*/
PetscErrorCode PetscDAEnsembleTFactor(PetscDA da, Mat S)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  PetscInt          m, s_rows, s_cols;
  MatReuse          scall = MAT_INITIAL_MATRIX;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidHeaderSpecific(S, MAT_CLASSID, 2);
  PetscCall(MatGetSize(S, &s_rows, &s_cols));
  m = s_cols; /* Ensemble size */
  PetscCheck(m > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_OUTOFRANGE, "Innovation matrix S must have positive columns, got %" PetscInt_FMT, m);
  PetscCheck(m == en->size, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_INCOMP, "S matrix columns (%" PetscInt_FMT ") must match ensemble size (%" PetscInt_FMT ") defined in PetscDA", m, en->size);

  /* 2. Manage Resource Reuse */
  /* Check if we can reuse the T matrix (I_StS) and dependent factors */
  if (en->I_StS != NULL) {
    PetscInt t_rows, t_cols;
    PetscCall(MatGetSize(en->I_StS, &t_rows, &t_cols));

    /* If dimensions have changed, drop the stale T/V/eigen state so the MAT_INITIAL_MATRIX
       initializer at declaration takes effect; otherwise switch to MAT_REUSE_MATRIX. */
    if (t_rows != m || t_cols != m) {
      PetscCall(MatDestroy(&en->I_StS));
      PetscCall(MatDestroy(&en->V));
      PetscCall(VecDestroy(&en->sqrt_eigen_vals));
      PetscCall(PetscInfo(da, "Ensemble size changed (old: %" PetscInt_FMT ", new: %" PetscInt_FMT "), reallocating T matrix and factors\n", t_rows, m));
    } else scall = MAT_REUSE_MATRIX;
  }

  /* 3. Compute T = (1/rho)I + S^T * S (the (1/rho) shift is added below). */
  /*
     MatTransposeMatMult computes C = A^T * B (here C = S^T * S).
     When using MAT_REUSE_MATRIX, the existing C is overwritten with the new result.
  */
  PetscCall(MatTransposeMatMult(S, S, scall, PETSC_DEFAULT, &en->I_StS));

  /* Add Identity: T = (1/rho)I + S^T*S */
  PetscCall(MatShift(en->I_StS, 1.0 / en->inflation));

  /* 4. Compute symmetric eigendecomposition T = V * D * V^T */
  PetscCall(PetscDAEnsembleTFactor_Eigen(da));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  ApplyTInverse_Eigen - Helper for Eigendecomposition solver path
*/
static PetscErrorCode ApplyTInverse_Eigen(PetscDA da, Vec sdel, Vec w)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  Vec               temp;

  PetscFunctionBegin;
  PetscCheck(en->V != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONGSTATE, "Eigenvectors not computed");
  PetscCheck(en->sqrt_eigen_vals != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONGSTATE, "Eigenvalues not computed");

  /* Allocate temporary vector for projection */
  PetscCall(VecDuplicate(sdel, &temp));

  /* 1. Project onto eigenvectors: temp = V^T * sdel */
  PetscCall(MatMultTranspose(en->V, sdel, temp));

  /* 2. Scale by inverse eigenvalues: temp = D^{-1} * temp */
  /* We store sqrt(D), so divide twice: temp = (temp / sqrt(D)) / sqrt(D) */
  PetscCall(VecPointwiseDivide(temp, temp, en->sqrt_eigen_vals));
  PetscCall(VecPointwiseDivide(temp, temp, en->sqrt_eigen_vals));

  /* 3. Map back to standard basis: w = V * temp */
  PetscCall(MatMult(en->V, temp, w));

  PetscCall(VecDestroy(&temp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleApplyTInverse - Apply T^{-1} to a vector [Alg 6.4 line 8]

  Collective

  Input Parameters:
+ da   - the `PetscDA` context
- sdel - input vector S^T-delta

  Output Parameter:
. w - output vector w = T^{-1} * sdel

  Level: advanced

  Notes:
  This function applies the inverse of $T = (1/\rho) I + S^T S$ (with $\rho$ the inflation factor)
  using the stored symmetric eigendecomposition: $T^{-1} = V D^{-1} V^T$.

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleTFactor()`, `PetscDAEnsembleApplySqrtTInverse()`
@*/
PetscErrorCode PetscDAEnsembleApplyTInverse(PetscDA da, Vec sdel, Vec w)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidHeaderSpecific(sdel, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(w, VEC_CLASSID, 3);

  PetscCheck(en->I_StS != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONGSTATE, "T matrix not factored. Call PetscDAEnsembleTFactor first");
  PetscCall(ApplyTInverse_Eigen(da, sdel, w));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  ApplySqrtTInverse_Eigen - Computes Y = V * D^{-1/2} * V^T * U.

  Notes:
  This computes the symmetric square root T^{-1/2} = V * D^{-1/2} * V^T.
  The operation is performed as Y = V * (D^{-1/2} * (V^T * U)) to strictly follow
  linear algebra operations for general matrix U.
*/
static PetscErrorCode ApplySqrtTInverse_Eigen(PetscDA da, Mat U, Mat Y)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  Mat               W;
  Vec               diag_inv;

  PetscFunctionBegin;
  PetscCheck(en->V != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONGSTATE, "Eigenvectors not computed");
  PetscCheck(en->sqrt_eigen_vals != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONGSTATE, "Eigenvalues not computed");

  /* Prepare inverse sqrt eigenvalues: D^{-1/2}
     Note: en->sqrt_eigen_vals currently stores sqrt(D) */
  PetscCall(VecDuplicate(en->sqrt_eigen_vals, &diag_inv));
  PetscCall(VecCopy(en->sqrt_eigen_vals, diag_inv));
  PetscCall(VecReciprocal(diag_inv)); /* Now diag_inv contains 1/sqrt(D) = D^{-1/2} */

  if (U != NULL) {
    /* General case: Compute Y = V * D^{-1/2} * V^T * U */
    /* Step 1: Compute W = V^T * U (Project U onto eigenbasis) */
    PetscCall(MatTransposeMatMult(en->V, U, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &W));

    /* Step 2: Scale rows of W by D^{-1/2}: W <- D^{-1/2} * W */
    PetscCall(MatDiagonalScale(W, diag_inv, NULL));

    /* Step 3: Compute Y = V * W (Project back to standard basis)
       Y = V * (D^{-1/2} * V^T * U) */
    {
      Mat Y_temp;
      PetscCall(MatMatMult(en->V, W, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &Y_temp));
      PetscCall(MatCopy(Y_temp, Y, SAME_NONZERO_PATTERN));
      PetscCall(MatDestroy(&Y_temp));
    }

    /* Cleanup */
    PetscCall(MatDestroy(&W));
  } else {
    /* U is NULL (identity): Compute Y = V * D^{-1/2} * V^T directly */
    /* Step 1: Compute W = V * D^{-1/2} (scale columns of V) */
    PetscCall(MatDuplicate(en->V, MAT_COPY_VALUES, &W));
    PetscCall(MatDiagonalScale(W, NULL, diag_inv));

    /* Step 2: Compute Y = W * V^T = V * D^{-1/2} * V^T */
    {
      Mat Y_temp;
      PetscCall(MatMatTransposeMult(W, en->V, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &Y_temp));
      PetscCall(MatCopy(Y_temp, Y, SAME_NONZERO_PATTERN));
      PetscCall(MatDestroy(&Y_temp));
    }

    /* Cleanup */
    PetscCall(MatDestroy(&W));
  }

  PetscCall(VecDestroy(&diag_inv));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleApplySqrtTInverse - Apply T^{-1/2} to a matrix U [Alg 6.4 line 9]

  Collective

  Input Parameters:
+ da - the `PetscDA` context
- U  - input matrix (usually Identity, but can be general)

  Output Parameter:
. Y - output matrix Y = T^{-1/2} * U

  Level: advanced

  Notes:
  This function applies the symmetric inverse square root of $T = (1/\rho) I + S^T S$ (with $\rho$
  the inflation factor) using the stored eigendecomposition: $Y = V D^{-1/2} V^T U$. The result
  satisfies $Y^T T Y = U^T U$, preserving the metric.

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleTFactor()`, `PetscDAEnsembleApplyTInverse()`
@*/
PetscErrorCode PetscDAEnsembleApplySqrtTInverse(PetscDA da, Mat U, Mat Y)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  if (U != NULL) PetscValidHeaderSpecific(U, MAT_CLASSID, 2);
  PetscValidHeaderSpecific(Y, MAT_CLASSID, 3);

  PetscCheck(en->I_StS != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONGSTATE, "I_StS matrix not created. Call PetscDAEnsembleTFactor first");
  PetscCall(ApplySqrtTInverse_Eigen(da, U, Y));

  /* Debugging verification: Check that metric is preserved
     Verify that Y^T * T * Y = U^T * U (or Y^T * T * Y = I if U is NULL) */
  if (PetscDefined(USE_DEBUG)) {
    Mat       YtTY, T_Y;
    PetscReal norm_T, norm_diff;

    /* Compute LHS: Y^T * T * Y */
    PetscCall(MatMatMult(en->I_StS, Y, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &T_Y));     /* T * Y */
    PetscCall(MatTransposeMatMult(Y, T_Y, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &YtTY)); /* Y^T * (T * Y) */

    if (U != NULL) {
      Mat       UtU;
      PetscReal norm_ref;

      /* Compute RHS: U^T * U and difference YtTY <- YtTY - U^T*U */
      PetscCall(MatTransposeMatMult(U, U, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &UtU));
      PetscCall(MatAXPY(YtTY, -1.0, UtU, SAME_NONZERO_PATTERN));

      /* Check norms. When ||U^T*U|| == 0 the relative form is undefined, so fall back to an
         absolute tolerance scaled by ||T|| (the only nonzero scale we have on hand) instead of
         silently passing on any norm_diff. */
      PetscCall(MatNorm(UtU, NORM_FROBENIUS, &norm_ref));
      PetscCall(MatNorm(YtTY, NORM_FROBENIUS, &norm_diff));
      if (norm_ref > 0.0) PetscCheck(norm_diff / norm_ref < MATRIX_SQRT_TOLERANCE_FACTOR, PetscObjectComm((PetscObject)da), PETSC_ERR_PLIB, "T^{-1/2} verification failed. ||Y^T*T*Y - U^T*U||/||U^T*U|| = %g", (double)(norm_diff / norm_ref));
      else {
        PetscCall(MatNorm(en->I_StS, NORM_FROBENIUS, &norm_T));
        PetscCheck(norm_diff <= MATRIX_SQRT_TOLERANCE_FACTOR * norm_T, PetscObjectComm((PetscObject)da), PETSC_ERR_PLIB, "T^{-1/2} verification failed (U^T*U is zero). ||Y^T*T*Y|| = %g, ||T|| = %g", (double)norm_diff, (double)norm_T);
      }
      PetscCall(MatDestroy(&UtU));
    } else {
      /* RHS is the identity: form YtTY - I via MatShift, then compare against ||T|| */
      PetscCall(MatShift(YtTY, -1.0));
      PetscCall(MatNorm(YtTY, NORM_FROBENIUS, &norm_diff));
      PetscCall(MatNorm(en->I_StS, NORM_FROBENIUS, &norm_T));
      PetscCheck(norm_diff <= MATRIX_SQRT_TOLERANCE_FACTOR * norm_T, PetscObjectComm((PetscObject)da), PETSC_ERR_PLIB, "T^{-1/2} verification failed (U is NULL). ||Y^T*T*Y - I|| = %g, ||T|| = %g", (double)norm_diff, (double)norm_T);
    }

    /* Cleanup debug matrices */
    PetscCall(MatDestroy(&T_Y));
    PetscCall(MatDestroy(&YtTY));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleSetInflation - Sets the inflation factor for the data assimilation method.

  Logically Collective

  Input Parameters:
+ da        - the `PetscDA` context
- inflation - the inflation factor (must be >= 1.0)

  Level: intermediate

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleGetInflation()`
@*/
PetscErrorCode PetscDAEnsembleSetInflation(PetscDA da, PetscReal inflation)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidLogicalCollectiveReal(da, inflation, 2);
  PetscCheck(inflation >= 1.0, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_OUTOFRANGE, "Inflation factor must be >= 1.0, got %g", (double)inflation);
  en->inflation = inflation;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleGetInflation - Gets the inflation factor for the data assimilation method.

  Not Collective

  Input Parameter:
. da - the `PetscDA` context

  Output Parameter:
. inflation - the inflation factor

  Level: intermediate

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleSetInflation()`
@*/
PetscErrorCode PetscDAEnsembleGetInflation(PetscDA da, PetscReal *inflation)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscAssertPointer(inflation, 2);
  *inflation = en->inflation;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleGetMember - Returns a read-only view of an ensemble member stored in the `PetscDA`.

  Collective

  Input Parameters:
+ da         - the `PetscDA` context
- member_idx - index of the requested member (0 <= idx < ensemble_size)

  Output Parameter:
. member - read-only vector view; call `PetscDAEnsembleRestoreMember()` when done

  Level: intermediate

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleRestoreMember()`, `PetscDAEnsembleSetMember()`
@*/
PetscErrorCode PetscDAEnsembleGetMember(PetscDA da, PetscInt member_idx, Vec *member)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscAssertPointer(member, 3);
  PetscCheck(en->ensemble != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "PetscDASetUp() must be called before accessing ensemble members");
  PetscCheck(member_idx >= 0 && member_idx < en->size, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Member index %" PetscInt_FMT " out of range [0, %" PetscInt_FMT ")", member_idx, en->size);

  PetscCall(MatDenseGetColumnVecRead(en->ensemble, member_idx, member));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleRestoreMember - Returns a column view obtained with `PetscDAEnsembleGetMember()`.

  Collective

  Input Parameters:
+ da         - the `PetscDA` context
. member_idx - index that was previously requested
- member     - location that holds the view to restore

  Level: intermediate

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleGetMember()`
@*/
PetscErrorCode PetscDAEnsembleRestoreMember(PetscDA da, PetscInt member_idx, Vec *member)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscAssertPointer(member, 3);
  PetscCheck(member_idx >= 0 && member_idx < en->size, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Member index %" PetscInt_FMT " out of range [0, %" PetscInt_FMT ")", member_idx, en->size);

  PetscCall(MatDenseRestoreColumnVecRead(en->ensemble, member_idx, member));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleSetMember - Overwrites an ensemble member with user-provided state data.

  Collective

  Input Parameters:
+ da         - the `PetscDA` context
. member_idx - index of the entry to modify
- member     - vector containing the new state values

  Level: intermediate

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleGetMember()`
@*/
PetscErrorCode PetscDAEnsembleSetMember(PetscDA da, PetscInt member_idx, Vec member)
{
  Vec               col;
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidHeaderSpecific(member, VEC_CLASSID, 3);
  PetscCheck(en->ensemble != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "PetscDASetUp() must be called before setting ensemble members");
  PetscCheck(member_idx >= 0 && member_idx < en->size, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Member index %" PetscInt_FMT " out of range [0, %" PetscInt_FMT ")", member_idx, en->size);

  PetscCall(MatDenseGetColumnVecWrite(en->ensemble, member_idx, &col));
  PetscCall(VecCopy(member, col));
  PetscCall(MatDenseRestoreColumnVecWrite(en->ensemble, member_idx, &col));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleComputeMean - Computes ensemble mean for a `PetscDA`

  Collective

  Input Parameter:
. da - the `PetscDA` context

  Output Parameter:
. mean - vector that will hold the ensemble mean

  Level: intermediate

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleComputeAnomalies()`
@*/
PetscErrorCode PetscDAEnsembleComputeMean(PetscDA da, Vec mean)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  PetscScalar       inv_m;
  PetscInt          m;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidHeaderSpecific(mean, VEC_CLASSID, 2);
  PetscCheck(en->ensemble != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "PetscDASetUp() must be called before computing the ensemble mean");
  PetscCheck(en->size > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_WRONG, "Ensemble size must be positive");

  m     = en->size;
  inv_m = 1.0 / (PetscScalar)m;
  PetscCall(MatGetRowSum(en->ensemble, mean));
  PetscCall(VecScale(mean, inv_m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleInitialize - Initialize ensemble members with Gaussian perturbations

  Collective

  Input Parameters:
+ da            - PetscDA context
. x0            - Background state
. obs_error_std - Target ensemble spread (standard deviation) after sample-mean removal
- rng           - Random number generator

  Level: beginner

  Notes:
  Each member is drawn as `Gaussian(0, obs_error_std * sqrt(m / (m - 1)))` (with `m` the ensemble size),
  the sample mean across the ensemble is subtracted, and `x0` is added. The pre-mean-removal scale
  by `sqrt(m / (m - 1))` compensates for the variance reduction from centering, so the per-member
  spread after the subtraction is approximately `obs_error_std` regardless of `m`.

.seealso: [](ch_da), `PETSCDALETKF`, `PetscDA`
@*/
PetscErrorCode PetscDAEnsembleInitialize(PetscDA da, Vec x0, PetscReal obs_error_std, PetscRandom rng)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  Vec               member, col, x_mean;
  PetscReal         scale;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidHeaderSpecific(x0, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(rng, PETSC_RANDOM_CLASSID, 4);
  PetscCall(VecDuplicate(x0, &member));
  PetscCall(VecDuplicate(x0, &x_mean));

  /*
     Scale factor to maintain consistent ensemble spread across different ensemble sizes.
     After removing the sample mean, the ensemble variance is approximately:
       Var_final ~= Var_initial * (m-1)/m
     To maintain consistent initial spread regardless of m, we scale by sqrt(m/(m-1)).
     This ensures the final ensemble spread is approximately obs_error_std^2. */
  scale = PetscSqrtReal((PetscReal)en->size / (PetscReal)(en->size - 1));

  /* Populate the Gaussian draws with scaled standard deviation */
  for (PetscInt i = 0; i < en->size; i++) {
    PetscCall(VecSetRandomGaussian(member, rng, 0.0, obs_error_std * scale));
    PetscCall(PetscDAEnsembleSetMember(da, i, member));
  }
  /* get mean of perturbations */
  PetscCall(PetscDAEnsembleComputeMean(da, x_mean));
  /* remove mean and add x0 */
  for (PetscInt i = 0; i < en->size; i++) {
    PetscCall(MatDenseGetColumnVecWrite(en->ensemble, i, &col));
    PetscCall(VecAXPY(col, -1.0, x_mean));
    PetscCall(VecAXPY(col, 1.0, x0));
    PetscCall(MatDenseRestoreColumnVecWrite(en->ensemble, i, &col));
  }

  PetscCall(VecDestroy(&member));
  PetscCall(VecDestroy(&x_mean));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleComputeAnomalies - Forms the state-space anomalies matrix for a `PetscDA`.

  Collective

  Input Parameters:
+ da      - the `PetscDA` context
- mean_in - optional mean state vector (pass `NULL` to compute internally)

  Output Parameter:
. anomalies_out - location to store the newly created anomalies matrix

  Level: intermediate

  Notes:
  If `mean` is `NULL`, the function will create a temporary vector and compute
  the ensemble mean using `PetscDAEnsembleComputeMean()`. If `mean` is provided,
  it will be used directly, which can improve performance when the mean has
  already been computed.

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleComputeMean()`
@*/
PetscErrorCode PetscDAEnsembleComputeAnomalies(PetscDA da, Vec mean_in, Mat *anomalies_out)
{
  PetscDA_Ensemble *en   = (PetscDA_Ensemble *)da->data;
  Vec               mean = NULL;
  Vec               col_in, col_out;
  Mat               anomalies;
  MPI_Comm          comm;
  PetscReal         scale;
  PetscInt          ensemble_size;
  PetscInt          j;
  PetscBool         mean_created = PETSC_FALSE;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  if (mean_in != NULL) PetscValidHeaderSpecific(mean_in, VEC_CLASSID, 2);
  PetscAssertPointer(anomalies_out, 3);
  PetscCheck(en->ensemble != NULL, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "PetscDASetUp() must be called before computing anomalies");
  PetscCheck(en->size > 1, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_OUTOFRANGE, "Ensemble size must be at least 2 to form anomalies");
  PetscCheck(da->state_size > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_OUTOFRANGE, "State size must be positive");

  /* Cache frequently-used values for clarity and efficiency */
  ensemble_size = en->size;
  comm          = PetscObjectComm((PetscObject)en->ensemble);

  /*
    Compute normalization scale for anomalies.
    Alg 6.4 line 2: anomalies are normalized by 1/sqrt(m-1) so that
    the anomalies matrix X satisfies X*X^T = ensemble covariance matrix.
    This ensures proper statistical properties for ensemble-based methods.
  */
  scale = 1.0 / PetscSqrtReal((PetscReal)(ensemble_size - 1));

  /* Allocate anomalies matrix (state_size x ensemble_size) */
  PetscCall(MatCreateDense(comm, da->local_state_size, PETSC_DECIDE, da->state_size, ensemble_size, NULL, &anomalies));
  PetscCall(PetscObjectSetOptionsPrefix((PetscObject)anomalies, "dense_"));
  PetscCall(MatSetFromOptions(anomalies));
  PetscCall(MatSetUp(anomalies));

  /* Use provided mean or create and compute it */
  if (mean_in != NULL) {
    mean = mean_in;
  } else {
    /* Create and compute ensemble mean vector */
    PetscCall(MatCreateVecs(anomalies, NULL, &mean));
    PetscCall(VecSetFromOptions(mean));
    mean_created = PETSC_TRUE;

    /* Alg 6.4 line 1: \bar{x} = (1/m)\sum_j x^{(j)} */
    PetscCall(PetscDAEnsembleComputeMean(da, mean));
  }

  /*
    Form anomalies by subtracting mean from each ensemble member and scaling.
    For each column j: anomaly_j = (ensemble_j - mean) / sqrt(m-1)
  */
  for (j = 0; j < ensemble_size; ++j) {
    PetscCall(MatDenseGetColumnVecRead(en->ensemble, j, &col_in));
    PetscCall(MatDenseGetColumnVecWrite(anomalies, j, &col_out));

    /* Alg 6.4 line 2: subtract the mean column-wise to form x^{(j)} - \bar{x} */
    PetscCall(VecWAXPY(col_out, -1.0, mean, col_in));
    /* Alg 6.4 line 2: scale anomalies by 1/\sqrt{m-1} */
    PetscCall(VecScale(col_out, scale));

    PetscCall(MatDenseRestoreColumnVecWrite(anomalies, j, &col_out));
    PetscCall(MatDenseRestoreColumnVecRead(en->ensemble, j, &col_in));
  }
  /* Transfer ownership to output and clean up temporary resources */
  *anomalies_out = anomalies;
  if (mean_created == PETSC_TRUE) PetscCall(VecDestroy(&mean));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleAnalysis - Executes the analysis (update) step using sparse observation matrix H

  Collective

  Input Parameters:
+ da          - the `PetscDA` context
. observation - observation vector y in R^P
- H           - observation operator matrix (P x N), sparse AIJ format

  Level: intermediate

  Notes:
  The observation matrix H maps from state space (N dimensions) to observation
  space (P dimensions): y = H*x + noise

  H must be a sparse AIJ matrix

  For identity observations (observe entire state), use an identity matrix for H.
  For partial observations, set appropriate rows and columns to observe
  specific state components. On return, the ensemble matrix held by `da` has
  been updated in place: every member has been replaced by its analysis update.
  Read the analysis state with `PetscDAEnsembleGetMember()` or `PetscDAEnsembleComputeMean()`.

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleForecast()`, `PetscDASetObsErrorVariance()`,
          `PetscDAEnsembleGetMember()`, `PetscDAEnsembleComputeMean()`
@*/
PetscErrorCode PetscDAEnsembleAnalysis(PetscDA da, Vec observation, Mat H)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  PetscInt          h_rows, h_cols;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidHeaderSpecific(observation, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(H, MAT_CLASSID, 3);
  PetscCheck(en->size > 1, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_OUTOFRANGE, "Ensemble size must be > 1, got %" PetscInt_FMT, en->size);
  PetscCall(MatGetSize(H, &h_rows, &h_cols));
  PetscCheck(h_rows == da->obs_size, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_INCOMP, "H matrix rows (%" PetscInt_FMT ") must match obs_size (%" PetscInt_FMT ")", h_rows, da->obs_size);
  PetscCheck(h_cols == da->state_size, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_INCOMP, "H matrix cols (%" PetscInt_FMT ") must match state_size (%" PetscInt_FMT ")", h_cols, da->state_size);
  PetscCall(VecGetSize(observation, &h_rows));
  PetscCheck(h_rows == da->obs_size, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_INCOMP, "observation vector size (%" PetscInt_FMT ") must match obs_size (%" PetscInt_FMT ")", h_rows, da->obs_size);

  PetscCall(PetscLogEventBegin(PetscDA_Analysis, (PetscObject)da, 0, 0, 0));
  PetscCall((*en->analysis)(da, observation, H));
  PetscCall(PetscLogEventEnd(PetscDA_Analysis, (PetscObject)da, 0, 0, 0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleForecast - Advances the entire ensemble through the user-supplied forecast model.

  Collective

  Input Parameters:
+ da    - the `PetscDA` context
. model - routine that advances the ensemble matrix in place; if the model can only advance one state
          at a time (e.g. a `TS`-driven step), it must loop over columns itself
- ctx   - optional context for `model`

  Level: intermediate

  Note:
  The columns of the ensemble matrix are the individual members; `model` advances them in place.

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAEnsembleAnalysis()`
@*/
PetscErrorCode PetscDAEnsembleForecast(PetscDA da, PetscDAEnsembleForecastFn *model, PetscCtx ctx)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscCall((*en->forecast)(da, model, ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PetscDAView_Ensemble(PetscDA da, PetscViewer viewer)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  PetscBool         iascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &iascii));
  if (iascii == PETSC_TRUE) {
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Ensemble size: %" PetscInt_FMT "\n", en->size));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Assembled: %s\n", en->assembled == PETSC_TRUE ? "true" : "false"));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Inflation: %g\n", (double)en->inflation));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PetscDASetUp_Ensemble(PetscDA da)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;
  MPI_Comm          comm;

  PetscFunctionBegin;
  if (en->assembled == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCheck(da->state_size > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "Must set state size before calling PetscDASetUp()");
  PetscCheck(da->obs_size > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "Must set observation size before calling PetscDASetUp()");
  PetscCheck(en->size > 0, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "Must set ensemble size before calling PetscDASetUp()");

  comm = PetscObjectComm((PetscObject)da);
  if (en->ensemble == NULL) {
    PetscCall(MatCreateDense(comm, da->local_state_size, PETSC_DECIDE, da->state_size, en->size, NULL, &en->ensemble));
    PetscCall(PetscObjectSetOptionsPrefix((PetscObject)en->ensemble, "dense_"));
    PetscCall(MatSetFromOptions(en->ensemble));
    PetscCall(MatSetUp(en->ensemble));
  }
  en->assembled = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleSetSize - Sets the ensemble dimensions used by a `PetscDA`.

  Collective

  Input Parameters:
+ da            - the `PetscDA` context
- ensemble_size - number of ensemble members

  Options Database Key:
. -petscda_ensemble_size size - number of ensemble members

  Level: beginner

  Note:
  The size must be greater than or equal to two. See the scale factor in `PetscDAEnsembleInitialize()` and `PetscDALETKFLocalAnalysis()`

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDAGetSizes()`, `PetscDASetSizes()`, `PetscDASetUp()`
@*/
PetscErrorCode PetscDAEnsembleSetSize(PetscDA da, PetscInt ensemble_size)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscValidLogicalCollectiveInt(da, ensemble_size, 2);
  PetscCheck(en->assembled == PETSC_FALSE, PetscObjectComm((PetscObject)da), PETSC_ERR_ORDER, "Cannot change sizes after PetscDASetUp() has been called");
  PetscCheck(ensemble_size > 1, PetscObjectComm((PetscObject)da), PETSC_ERR_ARG_SIZ, "Ensemble size must be at least two");
  en->size = ensemble_size;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleGetSize - Retrieves the dimension of the ensemble in a `PetscDA`.

  Not Collective

  Input Parameter:
. da - the `PetscDA` context

  Output Parameters:
. ensemble_size - number of ensemble members

  Level: beginner

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDASetSizes()`, `PetscDAGetSizes()`
@*/
PetscErrorCode PetscDAEnsembleGetSize(PetscDA da, PetscInt *ensemble_size)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscAssertPointer(ensemble_size, 2);
  *ensemble_size = en->size;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PetscDASetFromOptions_Ensemble(PetscDA da, PetscOptionItems *PetscOptionsObjectPtr)
{
  PetscDA_Ensemble *en                 = (PetscDA_Ensemble *)da->data;
  PetscOptionItems  PetscOptionsObject = *PetscOptionsObjectPtr;
  PetscReal         inflation_val      = en->inflation;
  PetscBool         inflation_set, flg;
  PetscInt          ensemble_size;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "PetscDA Ensemble Options");

  PetscCall(PetscOptionsReal("-petscda_ensemble_inflation", "Inflation factor", "PetscDAEnsembleSetInflation", en->inflation, &inflation_val, &inflation_set));
  if (inflation_set == PETSC_TRUE) PetscCall(PetscDAEnsembleSetInflation(da, inflation_val));

  PetscCall(PetscOptionsInt("-petscda_ensemble_size", "Number of ensemble members", "PetscDAEnsembleSetSize", en->size, &ensemble_size, &flg));
  if (flg == PETSC_TRUE) PetscCall(PetscDAEnsembleSetSize(da, ensemble_size));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PetscDADestroy_Ensemble(PetscDA da)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscCall(MatDestroy(&en->ensemble));
  PetscCall(VecDestroy(&da->obs_error_var));
  PetscCall(MatDestroy(&da->R));

  /* Destroy T-matrix factorization data */
  PetscCall(MatDestroy(&en->V));
  PetscCall(VecDestroy(&en->sqrt_eigen_vals));
  PetscCall(MatDestroy(&en->I_StS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PetscDACreate_Ensemble(PetscDA da)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  en->size      = 0;
  en->ensemble  = NULL;
  en->assembled = PETSC_FALSE;
  en->inflation = 1.0;

  /* Initialize T-matrix factorization fields */
  en->V               = NULL;
  en->sqrt_eigen_vals = NULL;
  en->I_StS           = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscDAEnsembleComputeNormalizedInnovationMatrix - Computes S = R^{-1/2}(Z - y_mean * 1')/sqrt(m-1) [Alg 6.4 line 5]

  Collective

  Input Parameters:
+ Z          - observation ensemble matrix
. y_mean     - mean of observations
. r_inv_sqrt - R^{-1/2}
. m          - ensemble size
- scale      - 1/sqrt(m-1)

  Output Parameter:
. S - normalized innovation matrix

  Level: developer

.seealso: [](ch_da), `PetscDA`, `PETSCDALETKF`, `PetscDASetSizes()`, `PetscDAGetSizes()`
@*/
PetscErrorCode PetscDAEnsembleComputeNormalizedInnovationMatrix(Mat Z, Vec y_mean, Vec r_inv_sqrt, PetscInt m, PetscScalar scale, Mat S)
{
  const PetscScalar *z_array, *y_array, *r_array;
  PetscScalar       *s_array;
  PetscInt           obs_size, obs_size_local, z_cols, i, j;
  PetscInt           y_local_size, r_local_size;
  PetscInt           lda_z, lda_s;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(Z, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(y_mean, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(r_inv_sqrt, VEC_CLASSID, 3);
  PetscValidLogicalCollectiveInt(Z, m, 4);
  PetscValidLogicalCollectiveScalar(Z, scale, 5);
  PetscValidHeaderSpecific(S, MAT_CLASSID, 6);
  PetscCheck(m > 0, PetscObjectComm((PetscObject)Z), PETSC_ERR_ARG_OUTOFRANGE, "Ensemble size m must be positive, got %" PetscInt_FMT, m);
  PetscCall(MatGetSize(Z, &obs_size, &z_cols));
  PetscCall(MatGetLocalSize(Z, &obs_size_local, NULL));
  PetscCheck(z_cols == m, PetscObjectComm((PetscObject)Z), PETSC_ERR_ARG_INCOMP, "Matrix Z has %" PetscInt_FMT " columns but ensemble size is %" PetscInt_FMT, z_cols, m);

  /* Verify vector dimensions match observation size (both global and local) */
  PetscCall(VecGetLocalSize(y_mean, &y_local_size));
  PetscCall(VecGetLocalSize(r_inv_sqrt, &r_local_size));
  PetscCheck(y_local_size == obs_size_local, PetscObjectComm((PetscObject)Z), PETSC_ERR_ARG_INCOMP, "Vector y_mean local size %" PetscInt_FMT " does not match matrix local rows %" PetscInt_FMT, y_local_size, obs_size_local);
  PetscCheck(r_local_size == obs_size_local, PetscObjectComm((PetscObject)Z), PETSC_ERR_ARG_INCOMP, "Vector r_inv_sqrt local size %" PetscInt_FMT " does not match matrix local rows %" PetscInt_FMT, r_local_size, obs_size_local);

  /* Get direct access to arrays for performance */
  PetscCall(MatDenseGetArrayRead(Z, &z_array));
  PetscCall(MatDenseGetArrayWrite(S, &s_array));
  PetscCall(VecGetArrayRead(y_mean, &y_array));
  PetscCall(VecGetArrayRead(r_inv_sqrt, &r_array));

  /* Get Leading Dimension (LDA) to handle padding/strides correctly */
  PetscCall(MatDenseGetLDA(Z, &lda_z));
  PetscCall(MatDenseGetLDA(S, &lda_s));

  /* Compute normalized innovation: S_ij = (Z_ij - y_mean_i) * scale * r_inv_sqrt_i
     Iterate column-wise (j) then row-wise (i) for optimal cache access with column-major storage */
  for (j = 0; j < m; j++) {
    const PetscScalar *z_col = z_array + j * lda_z;
    PetscScalar       *s_col = s_array + j * lda_s;

    for (i = 0; i < obs_size_local; i++) s_col[i] = (z_col[i] - y_array[i]) * scale * r_array[i];
  }

  /* Restore arrays */
  PetscCall(VecRestoreArrayRead(r_inv_sqrt, &r_array));
  PetscCall(VecRestoreArrayRead(y_mean, &y_array));
  PetscCall(MatDenseRestoreArrayWrite(S, &s_array));
  PetscCall(MatDenseRestoreArrayRead(Z, &z_array));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscErrorCode PetscDAEnsembleForecast_Ensemble(PetscDA da, PetscDAEnsembleForecastFn *model, PetscCtx ctx)
{
  PetscDA_Ensemble *en = (PetscDA_Ensemble *)da->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(da, PETSCDA_CLASSID, 1);
  PetscCall((*model)(en->ensemble, ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}
