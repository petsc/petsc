#include <petsc/private/matimpl.h> /*I "petscmat.h" I*/
#include <petsc/private/vecimpl.h> /*I "petscvec.h" I*/

static PetscErrorCode MatDiagonalSetUpDiagonal(Mat A)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  if (ctx->diag_valid == PETSC_FALSE) {
    PetscAssert(ctx->inv_diag_valid == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_PLIB, "Neither diagonal nor inverse diagonal is in a valid state");
    PetscCall(VecCopy(ctx->inv_diag, ctx->diag));
    PetscCall(VecReciprocal(ctx->diag));
    ctx->diag_valid = PETSC_TRUE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalSetUpInverseDiagonal(Mat A)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  if (ctx->inv_diag_valid == PETSC_FALSE) {
    PetscAssert(ctx->diag_valid == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_PLIB, "Neither diagonal nor inverse diagonal is in a valid state");
    PetscCall(VecCopy(ctx->diag, ctx->inv_diag));
    PetscCall(VecReciprocal(ctx->inv_diag));
    ctx->inv_diag_valid = PETSC_TRUE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatAXPY_Diagonal(Mat Y, PetscScalar a, Mat X, MatStructure str)
{
  Mat_Diagonal *yctx = (Mat_Diagonal *)Y->data;
  Mat_Diagonal *xctx = (Mat_Diagonal *)X->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(Y));
  PetscCall(MatDiagonalSetUpDiagonal(X));
  PetscCall(VecAXPY(yctx->diag, a, xctx->diag));
  yctx->inv_diag_valid = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetRow_Diagonal(Mat A, PetscInt row, PetscInt *ncols, PetscInt **cols, PetscScalar **vals)
{
  Mat_Diagonal *mat    = (Mat_Diagonal *)A->data;
  PetscInt      rstart = A->rmap->rstart, rend = A->rmap->rend;

  PetscFunctionBegin;
  PetscCheck(row >= rstart && row < rend, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Only local rows");
  if (ncols != NULL) *ncols = 1;
  if (cols != NULL) {
    if (mat->col == NULL) PetscCall(PetscMalloc1(1, &mat->col));
    *mat->col = row;
    *cols     = mat->col;
  }
  if (vals != NULL) {
    const PetscScalar *v;

    if (mat->val == NULL) PetscCall(PetscMalloc1(1, &mat->val));
    PetscCall(VecGetArrayRead(mat->diag, &v));
    *mat->val = v[row - rstart];
    *vals     = mat->val;
    PetscCall(VecRestoreArrayRead(mat->diag, &v));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_Diagonal(Mat A, Vec x, Vec y)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscCall(VecPointwiseMult(y, ctx->diag, x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMultAdd_Diagonal(Mat mat, Vec v1, Vec v2, Vec v3)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)mat->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(mat));
  if (v2 != v3) {
    PetscCall(VecPointwiseMult(v3, ctx->diag, v1));
    PetscCall(VecAXPY(v3, 1.0, v2));
  } else {
    Vec w;
    PetscCall(VecDuplicate(v3, &w));
    PetscCall(VecPointwiseMult(w, ctx->diag, v1));
    PetscCall(VecAXPY(v3, 1.0, w));
    PetscCall(VecDestroy(&w));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatNorm_Diagonal(Mat A, NormType type, PetscReal *nrm)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(A));
  type = (type == NORM_FROBENIUS) ? NORM_2 : NORM_INFINITY;
  PetscCall(VecNorm(ctx->diag, type, nrm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDuplicate_Diagonal(Mat A, MatDuplicateOption op, Mat *B)
{
  Mat_Diagonal *actx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  PetscCall(MatCreate(PetscObjectComm((PetscObject)A), B));
  PetscCall(MatSetSizes(*B, A->rmap->n, A->cmap->n, A->rmap->N, A->cmap->N));
  PetscCall(MatSetBlockSizesFromMats(*B, A, A));
  PetscCall(MatSetType(*B, MATDIAGONAL));
  PetscCall(PetscLayoutReference(A->rmap, &(*B)->rmap));
  PetscCall(PetscLayoutReference(A->cmap, &(*B)->cmap));
  if (op == MAT_COPY_VALUES) {
    Mat_Diagonal *bctx = (Mat_Diagonal *)(*B)->data;

    PetscCall(MatSetUp(A));
    PetscCall(MatSetUp(*B));
    PetscCall(VecCopy(actx->diag, bctx->diag));
    PetscCall(VecCopy(actx->inv_diag, bctx->inv_diag));
    bctx->diag_valid     = actx->diag_valid;
    bctx->inv_diag_valid = actx->inv_diag_valid;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatDiagonalGetDiagonal - Get the diagonal of a `MATDIAGONAL`

  Input Parameter:
. A - the `MATDIAGONAL`

  Output Parameter:
. diag - the `Vec` that defines the diagonal

  Level: developer

  Note:
  The user must call `MatDiagonalRestoreDiagonal()` before using the matrix again.

  For a copy of the diagonal values, rather than a reference, use `MatGetDiagonal()`.

  Any changes to the obtained vector immediately change the action of the `Mat`.
  The matrix can be changed more efficiently by accessing this vector and changing its values, instead of filling a work vector and using `MatDiagonalSet()`

.seealso: [](ch_matrices), `MATDIAGONAL`, `MatCreateDiagonal()`, `MatDiagonalRestoreDiagonal()`, `MatDiagonalGetInverseDiagonal()`, `MatGetDiagonal()`
@*/
PetscErrorCode MatDiagonalGetDiagonal(Mat A, Vec *diag)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(diag, 2);
  *diag = NULL;
  PetscUseMethod(A, "MatDiagonalGetDiagonal_C", (Mat, Vec *), (A, diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalGetDiagonal_Diagonal(Mat A, Vec *diag)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  PetscCall(MatSetUp(A));
  PetscCall(MatDiagonalSetUpDiagonal(A));
  *diag = ctx->diag;
  PetscCall(PetscObjectStateGet((PetscObject)*diag, &ctx->diag_state));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatDiagonalRestoreDiagonal - Restore the diagonal of a `MATDIAGONAL`

  Input Parameters:
+ A    - the `MATDIAGONAL`
- diag - the `Vec` obtained from `MatDiagonalGetDiagonal()`

  Level: developer

.seealso: [](ch_matrices), `MATDIAGONAL`, `MatCreateDiagonal()`, `MatDiagonalGetDiagonal()`
@*/
PetscErrorCode MatDiagonalRestoreDiagonal(Mat A, Vec *diag)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(diag, 2);
  PetscUseMethod(A, "MatDiagonalRestoreDiagonal_C", (Mat, Vec *), (A, diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalRestoreDiagonal_Diagonal(Mat A, Vec *diag)
{
  Mat_Diagonal    *ctx = (Mat_Diagonal *)A->data;
  PetscObjectState diag_state;

  PetscFunctionBegin;
  PetscCheck(ctx->diag == *diag, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Restored a different diagonal vector");
  ctx->diag_valid = PETSC_TRUE;
  PetscCall(PetscObjectStateGet((PetscObject)*diag, &diag_state));
  if (ctx->diag_state != diag_state) {
    PetscCall(PetscObjectStateIncrease((PetscObject)A));
    ctx->inv_diag_valid = PETSC_FALSE;
  }
  *diag = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatDiagonalGetInverseDiagonal - Get the inverse diagonal of a `MATDIAGONAL`

  Input Parameter:
. A - the `MATDIAGONAL`

  Output Parameter:
. inv_diag - the `Vec` that defines the inverse diagonal

  Level: developer

  Note:
  The user must call
  `MatDiagonalRestoreInverseDiagonal()` before using the matrix again.

  If a matrix is created only to call `MatSolve()` (which happens for `MATLMVMDIAGBROYDEN`),
  using `MatDiagonalGetInverseDiagonal()` and `MatDiagonalRestoreInverseDiagonal()` avoids copies
  and avoids any call to `VecReciprocal()`.

.seealso: [](ch_matrices), `MATDIAGONAL`, `MatCreateDiagonal()`, `MatDiagonalRestoreInverseDiagonal()`, `MatDiagonalGetDiagonal()`, `MATLMVMBROYDEN`, `MatSolve()`
@*/
PetscErrorCode MatDiagonalGetInverseDiagonal(Mat A, Vec *inv_diag)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(inv_diag, 2);
  *inv_diag = NULL;
  PetscUseMethod(A, "MatDiagonalGetInverseDiagonal_C", (Mat, Vec *), (A, inv_diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalGetInverseDiagonal_Diagonal(Mat A, Vec *inv_diag)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  PetscCall(MatSetUp(A));
  PetscCall(MatDiagonalSetUpInverseDiagonal(A));
  *inv_diag = ctx->inv_diag;
  PetscCall(PetscObjectStateGet((PetscObject)*inv_diag, &ctx->inv_diag_state));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatDiagonalRestoreInverseDiagonal - Restore the inverse diagonal of a `MATDIAGONAL`

  Input Parameters:
+ A        - the `MATDIAGONAL`
- inv_diag - the `Vec` obtained from `MatDiagonalGetInverseDiagonal()`

  Level: developer

.seealso: [](ch_matrices), `MATDIAGONAL`, `MatCreateDiagonal()`, `MatDiagonalGetInverseDiagonal()`
@*/
PetscErrorCode MatDiagonalRestoreInverseDiagonal(Mat A, Vec *inv_diag)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(inv_diag, 2);
  PetscUseMethod(A, "MatDiagonalRestoreInverseDiagonal_C", (Mat, Vec *), (A, inv_diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalRestoreInverseDiagonal_Diagonal(Mat A, Vec *inv_diag)
{
  Mat_Diagonal    *ctx = (Mat_Diagonal *)A->data;
  PetscObjectState inv_diag_state;

  PetscFunctionBegin;
  PetscCheck(ctx->inv_diag == *inv_diag, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Restored a different diagonal vector");
  ctx->inv_diag_valid = PETSC_TRUE;
  PetscCall(PetscObjectStateGet((PetscObject)*inv_diag, &inv_diag_state));
  if (ctx->inv_diag_state != inv_diag_state) {
    PetscCall(PetscObjectStateIncrease((PetscObject)A));
    ctx->diag_valid = PETSC_FALSE;
  }
  *inv_diag = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatPermute_Diagonal(Mat A, IS rowp, IS colp, Mat *B)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;
  Vec           v;

  PetscFunctionBegin;
  PetscCheck(rowp == colp, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_INCOMP, "Row permutation and column permutation must be the same");
  PetscCall(VecDuplicate(ctx->diag, &v));
  PetscCall(VecCopy(ctx->diag, v));
  PetscCall(VecPermute(v, rowp, PETSC_FALSE));
  PetscCall(MatCreateDiagonal(v, B));
  PetscCall(VecDestroy(&v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetRandom_Diagonal(Mat A, PetscRandom rand)
{
  Vec d;

  PetscFunctionBegin;
  PetscCall(MatDiagonalGetDiagonal(A, &d));
  PetscCall(VecSetRandom(d, rand));
  PetscCall(MatDiagonalRestoreDiagonal(A, &d));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDestroy_Diagonal(Mat mat)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)mat->data;

  PetscFunctionBegin;
  PetscCall(VecDestroy(&ctx->diag));
  PetscCall(VecDestroy(&ctx->inv_diag));
  PetscCall(PetscFree(ctx->col));
  PetscCall(PetscFree(ctx->val));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatDiagonalGetDiagonal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatDiagonalRestoreDiagonal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatDiagonalGetInverseDiagonal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatDiagonalRestoreInverseDiagonal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatProductSetFromOptions_diagonal_seqdense_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatProductSetFromOptions_diagonal_mpidense_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatProductSetFromOptions_diagonal_diagonal_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)mat, "MatProductSetFromOptions_anytype_C", NULL));
  PetscCall(PetscFree(mat->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatView_Diagonal(Mat J, PetscViewer viewer)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)J->data;
  PetscBool     isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) {
    PetscViewerFormat format;

    PetscCall(MatDiagonalSetUpDiagonal(J));
    PetscCall(PetscViewerGetFormat(viewer, &format));
    if (format == PETSC_VIEWER_ASCII_FACTOR_INFO || format == PETSC_VIEWER_ASCII_INFO) {
      PetscCall(PetscObjectPrintClassNamePrefixType((PetscObject)ctx->diag, viewer));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    PetscCall(VecView(ctx->diag, viewer));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonal_Diagonal(Mat J, Vec x)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)J->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(J));
  PetscCall(VecCopy(ctx->diag, x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatADot_Diagonal_Local(Mat A, Vec x, Vec y, PetscScalar *val)
{
  Mat_Diagonal      *ctx = (Mat_Diagonal *)A->data;
  PetscInt           n   = x->map->n;
  const PetscScalar *ya, *xa, *wa;
  PetscScalar        sum = 0;

  PetscFunctionBegin;
  PetscCheckSameComm(x, 2, ctx->diag, 1);
  PetscCheckSameComm(y, 3, ctx->diag, 1);
  PetscCall(VecGetArrayRead(x, &xa));
  PetscCall(VecGetArrayRead(y, &ya));
  PetscCall(VecGetArrayRead(ctx->diag, &wa));
  for (PetscInt i = 0; i < n; i++) {
    sum += PetscConj(ya[i]) * wa[i] * xa[i];
  }
  if (n > 0) PetscCall(PetscLogFlops(3.0 * n));
  PetscCall(VecRestoreArrayRead(x, &xa));
  PetscCall(VecRestoreArrayRead(y, &ya));
  PetscCall(VecRestoreArrayRead(ctx->diag, &wa));
  *val = sum;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatADot_Diagonal_MPI(Mat A, Vec x, Vec y, PetscScalar *val)
{
  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscUseTypeMethod(A, adot_local, x, y, val);
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, val, 1, MPIU_SCALAR, MPIU_SUM, PetscObjectComm((PetscObject)A)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatANorm_Diagonal_Local(Mat A, Vec x, PetscReal *val)
{
  Mat_Diagonal      *ctx = (Mat_Diagonal *)A->data;
  PetscInt           n   = x->map->n;
  const PetscScalar *xa, *wa;
  PetscScalar        sum = 0;

  PetscFunctionBegin;
  PetscCheckSameComm(x, 2, ctx->diag, 1);
  PetscCall(VecGetArrayRead(x, &xa));
  PetscCall(VecGetArrayRead(ctx->diag, &wa));
  for (PetscInt i = 0; i < n; i++) {
    sum += PetscConj(xa[i]) * wa[i] * xa[i];
  }
  if (n > 0) PetscCall(PetscLogFlops(3.0 * n));
  PetscCall(VecRestoreArrayRead(x, &xa));
  PetscCall(VecRestoreArrayRead(ctx->diag, &wa));
  PetscCheck(PetscAbsReal(PetscImaginaryPart(sum)) <= 100 * PETSC_MACHINE_EPSILON * PetscMax(1.0, PetscAbsScalar(sum)), PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Matrix argument is not Hermitian (diagonal has nonzero imaginary parts)");
  *val = PetscRealPart(sum);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatANorm_Diagonal_MPI(Mat A, Vec x, PetscReal *val)
{
  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscUseTypeMethod(A, anorm_local, x, val);
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, val, 1, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)A)));
  *val = PetscSqrtReal(*val);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatANorm_Diagonal_Seq(Mat A, Vec x, PetscReal *val)
{
  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscUseTypeMethod(A, anorm_local, x, val);
  PetscCheck(*val >= 0.0, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Matrix argument is not positive definite (diagonal has negative entries)");
  *val = PetscSqrtReal(*val);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatDiagonalSetDiagonal - Sets the diagonal for a `MATDIAGONAL`

  Collective

  Input Parameter:
+ J    - the `MATDIAGONAL` matrix
- diag - the vector for the diagonal

  Level: advanced

  Notes:
  The input vector `diag` will be referenced internally: any changes to `diag`
  will affect the matrix `J`.

  This routine can only be called once for the given `J` matrix.

.seealso: [](ch_matrices), `Mat`, `MatDestroy()`, `MatCreateDiagonal()`, `MATDIAGONAL`, `MatScale()`, `MatShift()`, `MatMult()`, `MatGetDiagonal()`, `MatSolve()`,
          `MatDiagonalRestoreInverseDiagonal()`, `MatDiagonalGetDiagonal()`, `MatDiagonalRestoreDiagonal()`, `MatDiagonalGetInverseDiagonal()`,
          `MATCONSTANTDIAGONAL`
@*/
PetscErrorCode MatDiagonalSetDiagonal(Mat J, Vec diag)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)J->data;
  PetscMPIInt   comm_size;
  PetscLayout   map;
  VecType       type;
  PetscBool     iskokkos, ismpi, iscuda, iship;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(J, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(diag, VEC_CLASSID, 2);
  PetscCheckSameComm(J, 1, diag, 2);
  PetscCheck(ctx->diag == NULL, PetscObjectComm((PetscObject)J), PETSC_ERR_ARG_WRONGSTATE, "MATDIAGONAL already has a diagonal");
  ctx->diag = diag;
  PetscCall(PetscObjectReference((PetscObject)ctx->diag));
  PetscCall(VecDuplicate(ctx->diag, &ctx->inv_diag));
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)J), &comm_size));
  PetscCall(VecGetLayout(ctx->diag, &map));
  PetscCall(MatSetLayouts(J, map, map));
  PetscCall(PetscFree(J->defaultvectype));
  PetscCall(VecGetType(ctx->diag, &type));
  PetscCall(PetscStrallocpy(type, &J->defaultvectype));

  PetscCall(PetscObjectTypeCompareAny((PetscObject)ctx->diag, &iscuda, VECCUDA, VECMPICUDA, VECSEQCUDA, ""));
  PetscCall(PetscObjectTypeCompareAny((PetscObject)ctx->diag, &iship, VECHIP, VECMPIHIP, VECSEQHIP, ""));
  PetscCall(PetscObjectTypeCompareAny((PetscObject)ctx->diag, &iskokkos, VECKOKKOS, VECMPIKOKKOS, VECSEQKOKKOS, ""));
  PetscCall(PetscObjectBaseTypeCompare((PetscObject)ctx->diag, VECMPI, &ismpi));
  ismpi               = ismpi == PETSC_TRUE || comm_size > 1;
  J->ops->adot_local  = MatADot_Diagonal_Local;
  J->ops->adot        = MatADot_Diagonal_Local;
  J->ops->anorm_local = MatANorm_Diagonal_Local;
  if (iskokkos == PETSC_TRUE) {
    PetscCheck(PetscDefined(HAVE_KOKKOS_KERNELS), PetscObjectComm((PetscObject)ctx->diag), PETSC_ERR_SUP, "Reconfigure using KOKKOS kernels support");
#if PetscDefined(HAVE_KOKKOS_KERNELS)
    J->ops->adot_local  = MatADot_Diagonal_SeqKokkos;
    J->ops->adot        = MatADot_Diagonal_SeqKokkos;
    J->ops->anorm_local = MatANormSq_Diagonal_SeqKokkos;
#endif
  }
  if (iscuda == PETSC_TRUE) {
    PetscCheck(PetscDefined(HAVE_CUDA), PetscObjectComm((PetscObject)ctx->diag), PETSC_ERR_SUP, "Reconfigure using CUDA support");
#if PetscDefined(HAVE_CUDA)
    J->ops->adot_local  = MatADot_Diagonal_SeqCUDA;
    J->ops->adot        = MatADot_Diagonal_SeqCUDA;
    J->ops->anorm_local = MatANormSq_Diagonal_SeqCUDA;
#endif
  }
  if (iship == PETSC_TRUE) {
    PetscCheck(PetscDefined(HAVE_HIP), PetscObjectComm((PetscObject)ctx->diag), PETSC_ERR_SUP, "Reconfigure using HIP support");
#if PetscDefined(HAVE_HIP)
    J->ops->adot_local  = MatADot_Diagonal_SeqHIP;
    J->ops->adot        = MatADot_Diagonal_SeqHIP;
    J->ops->anorm_local = MatANormSq_Diagonal_SeqHIP;
#endif
  }
  if (ismpi == PETSC_TRUE) {
    J->ops->adot  = MatADot_Diagonal_MPI;
    J->ops->anorm = MatANorm_Diagonal_MPI;
  } else {
    J->ops->anorm = MatANorm_Diagonal_Seq;
  }
  ctx->col        = NULL;
  ctx->val        = NULL;
  ctx->diag_valid = PETSC_TRUE;
  J->assembled    = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalSet_Diagonal(Mat J, Vec D, InsertMode is)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)J->data;

  PetscFunctionBegin;
  switch (is) {
  case ADD_VALUES:
  case ADD_ALL_VALUES:
  case ADD_BC_VALUES:
    PetscCall(MatDiagonalSetUpDiagonal(J));
    PetscCall(VecAXPY(ctx->diag, 1.0, D));
    ctx->inv_diag_valid = PETSC_FALSE;
    break;
  case INSERT_VALUES:
  case INSERT_BC_VALUES:
  case INSERT_ALL_VALUES:
    PetscCall(VecCopy(D, ctx->diag));
    ctx->diag_valid     = PETSC_TRUE;
    ctx->inv_diag_valid = PETSC_FALSE;
    break;
  case MAX_VALUES:
    PetscCall(MatDiagonalSetUpDiagonal(J));
    PetscCall(VecPointwiseMax(ctx->diag, D, ctx->diag));
    ctx->inv_diag_valid = PETSC_FALSE;
    break;
  case MIN_VALUES:
    PetscCall(MatDiagonalSetUpDiagonal(J));
    PetscCall(VecPointwiseMin(ctx->diag, D, ctx->diag));
    ctx->inv_diag_valid = PETSC_FALSE;
    break;
  case NOT_SET_VALUES:
    break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatShift_Diagonal(Mat Y, PetscScalar a)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)Y->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(Y));
  PetscCall(VecShift(ctx->diag, a));
  ctx->inv_diag_valid = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatScale_Diagonal(Mat Y, PetscScalar a)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)Y->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(Y));
  PetscCall(VecScale(ctx->diag, a));
  ctx->inv_diag_valid = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDiagonalScale_Diagonal(Mat Y, Vec l, Vec r)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)Y->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpDiagonal(Y));
  if (l != NULL) {
    PetscCall(VecPointwiseMult(ctx->diag, ctx->diag, l));
    ctx->inv_diag_valid = PETSC_FALSE;
  }
  if (r != NULL) {
    PetscCall(VecPointwiseMult(ctx->diag, ctx->diag, r));
    ctx->inv_diag_valid = PETSC_FALSE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatConjugate_Diagonal(Mat Y)
{
  PetscFunctionBegin;
  Mat_Diagonal *ctx = (Mat_Diagonal *)Y->data;

  if (ctx->diag_valid == PETSC_TRUE) {
    PetscCall(VecConjugate(ctx->diag));
    PetscCall(PetscObjectStateGet((PetscObject)ctx->diag, &ctx->diag_state));
  }
  if (ctx->inv_diag_valid == PETSC_TRUE) {
    PetscCall(VecConjugate(ctx->inv_diag));
    PetscCall(PetscObjectStateGet((PetscObject)ctx->inv_diag, &ctx->inv_diag_state));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatTranspose_Diagonal(Mat A, MatReuse reuse, Mat *matout)
{
  PetscFunctionBegin;
  if (reuse == MAT_INPLACE_MATRIX) {
    PetscLayout tmplayout = A->rmap;

    A->rmap = A->cmap;
    A->cmap = tmplayout;
  } else {
    Vec diag, newdiag;
    if (reuse == MAT_INITIAL_MATRIX) {
      PetscCall(MatDiagonalGetDiagonal(A, &diag));
      PetscCall(VecDuplicate(diag, &newdiag));
      PetscCall(VecCopy(diag, newdiag));
      PetscCall(MatDiagonalRestoreDiagonal(A, &diag));
      PetscCall(MatCreateDiagonal(newdiag, matout));
      PetscCall(VecDestroy(&newdiag));
    } else {
      PetscCall(MatDiagonalGetDiagonal(A, &diag));
      PetscCall(MatDiagonalGetDiagonal(*matout, &newdiag));
      PetscCall(VecCopy(diag, newdiag));
      PetscCall(MatDiagonalRestoreDiagonal(*matout, &newdiag));
      PetscCall(MatDiagonalRestoreDiagonal(A, &diag));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetUp_Diagonal(Mat A)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  if (ctx->diag == NULL) {
    Vec diag;

    PetscCall(PetscLayoutSetUp(A->cmap));
    PetscCall(PetscLayoutSetUp(A->rmap));
    PetscCall(MatCreateVecs(A, &diag, NULL));
    PetscCall(MatDiagonalSetDiagonal(A, diag));
    PetscCall(VecDestroy(&diag));
  }
  A->assembled = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatZeroEntries_Diagonal(Mat Y)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)Y->data;

  PetscFunctionBegin;
  PetscCall(VecZeroEntries(ctx->diag));
  ctx->diag_valid     = PETSC_TRUE;
  ctx->inv_diag_valid = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSolve_Diagonal(Mat matin, Vec b, Vec x)
{
  Mat_Diagonal *ctx = (Mat_Diagonal *)matin->data;

  PetscFunctionBegin;
  PetscCall(MatDiagonalSetUpInverseDiagonal(matin));
  PetscCall(VecPointwiseMult(x, b, ctx->inv_diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetInfo_Diagonal(Mat A, MatInfoType flag, MatInfo *info)
{
  PetscFunctionBegin;
  info->block_size        = 1.0;
  info->nz_allocated      = A->cmap->N;
  info->nz_used           = A->cmap->N;
  info->nz_unneeded       = 0.0;
  info->assemblies        = A->num_ass;
  info->mallocs           = 0.0;
  info->memory            = 0;
  info->fill_ratio_given  = 0;
  info->fill_ratio_needed = 0;
  info->factor_mallocs    = 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateDiagonal - Creates a matrix defined by a given vector along its diagonal.

  Collective

  Input Parameter:
. diag - vector for the diagonal

  Output Parameter:
. J - the diagonal matrix

  Level: advanced

  Notes:
  Only supports square matrices with the same number of local rows and columns.

  The input vector `diag` will be referenced internally: any changes to `diag`
  will affect the matrix `J`.

.seealso: [](ch_matrices), `Mat`, `MatDestroy()`, `MATDIAGONAL`, `MatScale()`, `MatShift()`, `MatMult()`, `MatGetDiagonal()`, `MatSolve()`,
          `MatDiagonalRestoreInverseDiagonal()`, `MatDiagonalGetDiagonal()`, `MatDiagonalRestoreDiagonal()`, `MatDiagonalGetInverseDiagonal()`,
          `MATCONSTANTDIAGONAL`
@*/
PetscErrorCode MatCreateDiagonal(Vec diag, Mat *J)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(diag, VEC_CLASSID, 1);
  PetscCall(MatCreate(PetscObjectComm((PetscObject)diag), J));
  PetscCall(MatSetType(*J, MATDIAGONAL));
  PetscCall(MatDiagonalSetDiagonal(*J, diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductNumeric_Diagonal_Dense(Mat C)
{
  Mat                A, B;
  Mat_Diagonal      *a;
  PetscScalar       *c;
  const PetscScalar *b, *alpha;
  PetscInt           ldb, ldc;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  A = C->product->A;
  B = C->product->B;
  PetscCall(MatDiagonalSetUpDiagonal(A));
  a = (Mat_Diagonal *)A->data;
  PetscCall(VecGetArrayRead(a->diag, &alpha));
  PetscCall(MatDenseGetLDA(B, &ldb));
  PetscCall(MatDenseGetLDA(C, &ldc));
  PetscCall(MatDenseGetArrayRead(B, &b));
  PetscCall(MatDenseGetArrayWrite(C, &c));
  for (PetscInt j = 0; j < B->cmap->N; j++)
    for (PetscInt i = 0; i < B->rmap->n; i++) c[i + j * ldc] = alpha[i] * b[i + j * ldb];
  PetscCall(MatDenseRestoreArrayWrite(C, &c));
  PetscCall(MatDenseRestoreArrayRead(B, &b));
  PetscCall(VecRestoreArrayRead(a->diag, &alpha));
  PetscCall(PetscLogFlops(B->cmap->N * B->rmap->n));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_Diagonal_Dense(Mat C)
{
  Mat      A, B;
  PetscInt n, N, m, M;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  A = C->product->A;
  B = C->product->B;
  PetscCall(MatGetLocalSize(B, NULL, &n));
  PetscCall(MatGetSize(B, NULL, &N));
  PetscCall(MatGetLocalSize(A, &m, NULL));
  PetscCall(MatGetSize(A, &M, NULL));
  PetscCall(MatSetSizes(C, m, n, M, N));
  PetscCall(MatSetType(C, ((PetscObject)B)->type_name));
  PetscCall(MatSetVecType(C, B->defaultvectype));
  PetscCall(MatSetUp(C));
  C->ops->productnumeric = MatProductNumeric_Diagonal_Dense;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* PtAP for diagonal * diagonal: C_ii = d_A_i * d_P_i^2 */
static PetscErrorCode MatProductNumeric_PtAP_Diagonal_Diagonal(Mat C)
{
  Mat           A = C->product->A, P = C->product->B;
  Mat_Diagonal *a = (Mat_Diagonal *)A->data, *p = (Mat_Diagonal *)P->data, *c = (Mat_Diagonal *)C->data;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscCall(MatDiagonalSetUpDiagonal(P));
  PetscCall(VecPointwiseMult(c->diag, a->diag, p->diag));
  PetscCall(VecPointwiseMult(c->diag, c->diag, p->diag));
  c->diag_valid     = PETSC_TRUE;
  c->inv_diag_valid = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_PtAP_Diagonal_Diagonal(Mat C)
{
  Mat           P = C->product->B;
  Mat_Diagonal *p = (Mat_Diagonal *)P->data;
  Vec           cdiag;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  PetscCall(MatSetSizes(C, P->cmap->n, P->cmap->n, P->cmap->N, P->cmap->N));
  PetscCall(MatSetType(C, MATDIAGONAL));
  /* Duplicate P's diagonal vec so C inherits the correct vec type (e.g., Kokkos, CUDA, HIP) */
  PetscCall(MatDiagonalSetUpDiagonal(P));
  PetscCall(VecDuplicate(p->diag, &cdiag));
  PetscCall(MatDiagonalSetDiagonal(C, cdiag));
  PetscCall(VecDestroy(&cdiag));
  C->assembled           = PETSC_TRUE;
  C->ops->productnumeric = MatProductNumeric_PtAP_Diagonal_Diagonal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* PtAP for any * diagonal: C = D * A * D (bilateral diagonal scaling) */
static PetscErrorCode MatProductNumeric_PtAP_Anytype_Diagonal(Mat C)
{
  Mat           A = C->product->A, P = C->product->B;
  Mat_Diagonal *p = (Mat_Diagonal *)P->data;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCall(MatDiagonalSetUpDiagonal(P));
  PetscCall(MatCopy(A, C, SAME_NONZERO_PATTERN));
  PetscCall(MatDiagonalScale(C, p->diag, p->diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_PtAP_Anytype_Diagonal(Mat C)
{
  Mat          A       = C->product->A;
  Mat_Product *product = C->product;
  Mat          Cwork;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  PetscCall(MatDuplicate(A, MAT_DO_NOT_COPY_VALUES, &Cwork));
  C->product = NULL;
  PetscCall(MatHeaderReplace(C, &Cwork));
  C->product             = product;
  C->ops->productnumeric = MatProductNumeric_PtAP_Anytype_Diagonal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* PtAP for diagonal A and any non-diagonal P: C = P^T * A * P
   Computed as P^T * AP where AP = A*P is a diagonal-scaled copy of P.
   The Unsafe decomposition is not used because it requires the old-style
   transposematmultnumeric pointer, which GPU types do not set. */
typedef struct {
  Mat              AP;        /* AP = A*P (scaled copy of P) */
  Mat              PtAP;      /* P^T * AP result via MatProduct AtB */
  PetscObjectState pnnzstate; /* P's nonzero state when inner symbolic was last built */
} MatProductCtx_PtAP_Diagonal_Anytype;

static PetscErrorCode MatProductCtxDestroy_PtAP_Diagonal_Anytype(PetscCtxRt data)
{
  MatProductCtx_PtAP_Diagonal_Anytype *ctx = *(MatProductCtx_PtAP_Diagonal_Anytype **)data;

  PetscFunctionBegin;
  PetscCall(MatDestroy(&ctx->AP));
  PetscCall(MatDestroy(&ctx->PtAP));
  PetscCall(PetscFree(ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductNumeric_PtAP_Diagonal_Anytype(Mat C)
{
  Mat_Product                         *product = C->product;
  Mat                                  A = product->A, P = product->B;
  MatProductCtx_PtAP_Diagonal_Anytype *ctx = (MatProductCtx_PtAP_Diagonal_Anytype *)product->data;
  Mat_Diagonal                        *a   = (Mat_Diagonal *)A->data;
  PetscObjectState                     pnnzstate;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  /* Update AP = A * P */
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscCall(MatCopy(P, ctx->AP, SAME_NONZERO_PATTERN));
  PetscCall(MatDiagonalScale(ctx->AP, a->diag, NULL));
  /* Rebuild inner symbolic if P's nonzero structure has changed */
  PetscCall(MatGetNonzeroState(P, &pnnzstate));
  if (pnnzstate != ctx->pnnzstate) {
    PetscCall(MatDestroy(&ctx->PtAP));
    PetscCall(MatProductCreate(P, ctx->AP, NULL, &ctx->PtAP));
    PetscCall(MatProductSetType(ctx->PtAP, MATPRODUCT_AtB));
    PetscCall(MatProductSetFill(ctx->PtAP, product->fill));
    PetscCall(MatProductSetFromOptions(ctx->PtAP));
    PetscCall(MatProductSymbolic(ctx->PtAP));
    ctx->pnnzstate = pnnzstate;
  }
  /* Recompute P^T * AP */
  PetscCall(MatProductNumeric(ctx->PtAP));
  PetscCall(MatCopy(ctx->PtAP, C, SAME_NONZERO_PATTERN));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_PtAP_Diagonal_Anytype(Mat C)
{
  Mat_Product                         *product = C->product;
  Mat                                  P       = product->B;
  MatProductCtx_PtAP_Diagonal_Anytype *ctx;
  Mat                                  Cwork;
  const PetscBool                      nooffprocentries = C->nooffprocentries;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  PetscCall(PetscNew(&ctx));

  /* AP = A * P (structure only; numeric phase fills values) */
  PetscCall(MatDuplicate(P, MAT_DO_NOT_COPY_VALUES, &ctx->AP));

  /* PtAP = P^T * AP (symbolic only: D*P has same sparsity as P) */
  PetscCall(MatProductCreate(P, ctx->AP, NULL, &ctx->PtAP));
  PetscCall(MatProductSetType(ctx->PtAP, MATPRODUCT_AtB));
  PetscCall(MatProductSetFill(ctx->PtAP, product->fill));
  PetscCall(MatProductSetFromOptions(ctx->PtAP));
  PetscCall(MatProductSymbolic(ctx->PtAP));

  /* Record P's nonzero state so numeric phase can detect structural changes */
  PetscCall(MatGetNonzeroState(P, &ctx->pnnzstate));

  /* Set up C with the same structure as PtAP */
  PetscCall(MatDuplicate(ctx->PtAP, MAT_DO_NOT_COPY_VALUES, &Cwork));
  C->product = NULL;
  PetscCall(MatHeaderReplace(C, &Cwork));
  C->product          = product;
  C->nooffprocentries = PETSC_TRUE;
  PetscCall(MatAssemblyBegin(C, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(C, MAT_FINAL_ASSEMBLY));
  C->nooffprocentries    = nooffprocentries;
  product->data          = ctx;
  product->destroy       = MatProductCtxDestroy_PtAP_Diagonal_Anytype;
  C->ops->productnumeric = MatProductNumeric_PtAP_Diagonal_Anytype;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* AB for MATDIAGONAL A and any non-diagonal B: C = D * B (row scaling of B). Also AtB for a dense B, since D^T = D */
static PetscErrorCode MatProductNumeric_AB_Diagonal_Anytype(Mat C)
{
  Mat           A = C->product->A, B = C->product->B;
  Mat_Diagonal *a = (Mat_Diagonal *)A->data;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscCall(MatCopy(B, C, SAME_NONZERO_PATTERN));
  PetscCall(MatDiagonalScale(C, a->diag, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_AB_Diagonal_Anytype(Mat C)
{
  Mat          B       = C->product->B;
  Mat_Product *product = C->product;
  Mat          Cwork;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  PetscCall(MatDuplicate(B, MAT_DO_NOT_COPY_VALUES, &Cwork));
  C->product = NULL;
  PetscCall(MatHeaderReplace(C, &Cwork));
  C->product             = product;
  C->ops->productnumeric = MatProductNumeric_AB_Diagonal_Anytype;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* AB for any non-diagonal A and MATDIAGONAL B: C = A * D (column scaling of A) */
static PetscErrorCode MatProductNumeric_AB_Anytype_Diagonal(Mat C)
{
  Mat           A = C->product->A, B = C->product->B;
  Mat_Diagonal *b = (Mat_Diagonal *)B->data;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCall(MatDiagonalSetUpDiagonal(B));
  PetscCall(MatCopy(A, C, SAME_NONZERO_PATTERN));
  PetscCall(MatDiagonalScale(C, NULL, b->diag));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_AB_Anytype_Diagonal(Mat C)
{
  Mat          A       = C->product->A;
  Mat_Product *product = C->product;
  Mat          Cwork;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  PetscCall(MatDuplicate(A, MAT_DO_NOT_COPY_VALUES, &Cwork));
  C->product = NULL;
  PetscCall(MatHeaderReplace(C, &Cwork));
  C->product             = product;
  C->ops->productnumeric = MatProductNumeric_AB_Anytype_Diagonal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* AB for MATDIAGONAL * MATDIAGONAL: C_ii = d_A_i * d_B_i */
static PetscErrorCode MatProductNumeric_AB_Diagonal_Diagonal(Mat C)
{
  Mat           A = C->product->A, B = C->product->B;
  Mat_Diagonal *a = (Mat_Diagonal *)A->data, *b = (Mat_Diagonal *)B->data, *c = (Mat_Diagonal *)C->data;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCall(MatDiagonalSetUpDiagonal(A));
  PetscCall(MatDiagonalSetUpDiagonal(B));
  PetscCall(VecPointwiseMult(c->diag, a->diag, b->diag));
  c->diag_valid     = PETSC_TRUE;
  c->inv_diag_valid = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSymbolic_AB_Diagonal_Diagonal(Mat C)
{
  Mat           A = C->product->A, B = C->product->B;
  Mat_Diagonal *b = (Mat_Diagonal *)B->data;
  Vec           cdiag;

  PetscFunctionBegin;
  MatCheckProduct(C, 1);
  PetscCheck(C->product->data == NULL, PetscObjectComm((PetscObject)C), PETSC_ERR_PLIB, "Product data not empty");
  PetscCall(MatSetSizes(C, A->rmap->n, B->cmap->n, A->rmap->N, B->cmap->N));
  PetscCall(MatSetType(C, MATDIAGONAL));
  /* Duplicate B's diagonal Vec so C inherits the correct VecType (e.g., Kokkos, CUDA, HIP) */
  PetscCall(MatDiagonalSetUpDiagonal(B));
  PetscCall(VecDuplicate(b->diag, &cdiag));
  PetscCall(MatDiagonalSetDiagonal(C, cdiag));
  PetscCall(VecDestroy(&cdiag));
  C->assembled           = PETSC_TRUE;
  C->ops->productnumeric = MatProductNumeric_AB_Diagonal_Diagonal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSetFromOptions_Diagonal_Diagonal(Mat C)
{
  Mat_Product *product = C->product;

  PetscFunctionBegin;
  if (product->type == MATPRODUCT_PtAP) C->ops->productsymbolic = MatProductSymbolic_PtAP_Diagonal_Diagonal;
  else if (product->type == MATPRODUCT_AB) C->ops->productsymbolic = MatProductSymbolic_AB_Diagonal_Diagonal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSetFromOptions_Diagonal_Dense_AB(Mat C)
{
  PetscFunctionBegin;
  C->ops->productsymbolic = MatProductSymbolic_Diagonal_Dense;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatProductSetFromOptions_Diagonal_Dense(Mat C)
{
  Mat_Product *product = C->product;

  PetscFunctionBegin;
  if (product->type == MATPRODUCT_AB || product->type == MATPRODUCT_AtB) PetscCall(MatProductSetFromOptions_Diagonal_Dense_AB(C));
  else if (product->type == MATPRODUCT_PtAP) C->ops->productsymbolic = MatProductSymbolic_PtAP_Diagonal_Anytype;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
   Fallback dispatcher for matrix type combinations that have no specific registration
   (e.g., GPU types like seqaijkokkos). Queried via the "anytype" mechanism in
   MatProductSetFromOptions_Private() after specific type queries fail.
*/
static PetscErrorCode MatProductSetFromOptions_Diagonal_Anytype(Mat C)
{
  Mat_Product *product = C->product;
  PetscBool    Adiag, Bdiag, Bdense;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)product->A, MATDIAGONAL, &Adiag));
  PetscCall(PetscObjectTypeCompare((PetscObject)product->B, MATDIAGONAL, &Bdiag));
  PetscCall(PetscObjectBaseTypeCompareAny((PetscObject)product->B, &Bdense, MATSEQDENSE, MATMPIDENSE, ""));
  if (Adiag == PETSC_TRUE && Bdiag == PETSC_FALSE && (product->type == MATPRODUCT_PtAP)) C->ops->productsymbolic = MatProductSymbolic_PtAP_Diagonal_Anytype;
  else if (Bdiag == PETSC_TRUE && Adiag == PETSC_FALSE && (product->type == MATPRODUCT_PtAP)) C->ops->productsymbolic = MatProductSymbolic_PtAP_Anytype_Diagonal;
  else if (Adiag == PETSC_TRUE && Bdiag == PETSC_FALSE && (product->type == MATPRODUCT_AB || (product->type == MATPRODUCT_AtB && Bdense == PETSC_TRUE))) C->ops->productsymbolic = MatProductSymbolic_AB_Diagonal_Anytype;
  else if (Bdiag == PETSC_TRUE && Adiag == PETSC_FALSE && (product->type == MATPRODUCT_AB)) C->ops->productsymbolic = MatProductSymbolic_AB_Anytype_Diagonal;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   MATDIAGONAL - MATDIAGONAL = "diagonal" - A diagonal matrix type with the diagonal implemented as a `Vec`.  Useful for
   cases where `VecPointwiseMult()` or `VecPointwiseDivide()` should be thought of as the actions of a linear operator.

  Options Database Key:
. -mat_vec_type type - set the `VecType` of the vector defining the diagonal

  Level: advanced

  Note:
  The first use case is simply to call `MatCreateDiagonal()' to provide the vector containing the diagonal matrix.  The input vector  will be
  referenced internally by the matrix: any changes to it will affect the matrix. Similar changes to the matrix will affect the vector.

  For the second use case call `MatSetType()` with a type of `MATDIAGONAL` followed by a call to `MatDiagonalSetDiagonal()`. The input vector  will be
  referenced internally by the matrix: any changes to it will affect the matrix.  Similar changes to the matrix will affect the vector.

  For the third use case call `MatSetType()` with a type of `MATDIAGONAL` followed by calls to `MatSetSizes()` and `MatDiagonalSet()`
  (in this case the diagonal vector will not be referenced internally by the matrix, its values will be copied) or some other
  operation to provide the matrix entries. One can control the `VecType` of the diagonal by calling `MatSetVecType()` or using `-mat_vec_type type`.

.seealso: [](ch_matrices), `Mat`, `MatCreateDiagonal()`, `MatDiagonalRestoreInverseDiagonal()`, `MatDiagonalGetDiagonal()`, `MatDiagonalRestoreDiagonal()`,
          `MatDiagonalGetInverseDiagonal()`, `MatDiagonalSet()`, `MatDiagonalSetDiagonal()`, `MatSetVecType()`
M*/
PETSC_INTERN PetscErrorCode MatCreate_Diagonal(Mat A)
{
  Mat_Diagonal *ctx;

  PetscFunctionBegin;
  PetscCall(PetscNew(&ctx));
  A->data = (void *)ctx;

  A->structurally_symmetric      = PETSC_BOOL3_TRUE;
  A->structural_symmetry_eternal = PETSC_TRUE;
  A->symmetry_eternal            = PETSC_TRUE;
  A->symmetric                   = PETSC_BOOL3_TRUE;
  if (!PetscDefined(USE_COMPLEX)) A->hermitian = PETSC_BOOL3_TRUE;

  A->ops->getrow           = MatGetRow_Diagonal;
  A->ops->mult             = MatMult_Diagonal;
  A->ops->multadd          = MatMultAdd_Diagonal;
  A->ops->multtranspose    = MatMult_Diagonal;
  A->ops->multtransposeadd = MatMultAdd_Diagonal;
  A->ops->norm             = MatNorm_Diagonal;
  A->ops->duplicate        = MatDuplicate_Diagonal;
  A->ops->solve            = MatSolve_Diagonal;
  A->ops->solvetranspose   = MatSolve_Diagonal;
  A->ops->shift            = MatShift_Diagonal;
  A->ops->scale            = MatScale_Diagonal;
  A->ops->diagonalscale    = MatDiagonalScale_Diagonal;
  A->ops->getdiagonal      = MatGetDiagonal_Diagonal;
  A->ops->diagonalset      = MatDiagonalSet_Diagonal;
  A->ops->view             = MatView_Diagonal;
  A->ops->zeroentries      = MatZeroEntries_Diagonal;
  A->ops->destroy          = MatDestroy_Diagonal;
  A->ops->getinfo          = MatGetInfo_Diagonal;
  A->ops->axpy             = MatAXPY_Diagonal;
  A->ops->setup            = MatSetUp_Diagonal;
  A->ops->permute          = MatPermute_Diagonal;
  A->ops->setrandom        = MatSetRandom_Diagonal;
  A->ops->conjugate        = MatConjugate_Diagonal;
  A->ops->transpose        = MatTranspose_Diagonal;

  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatDiagonalGetDiagonal_C", MatDiagonalGetDiagonal_Diagonal));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatDiagonalRestoreDiagonal_C", MatDiagonalRestoreDiagonal_Diagonal));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatDiagonalGetInverseDiagonal_C", MatDiagonalGetInverseDiagonal_Diagonal));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatDiagonalRestoreInverseDiagonal_C", MatDiagonalRestoreInverseDiagonal_Diagonal));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_diagonal_seqdense_C", MatProductSetFromOptions_Diagonal_Dense));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_diagonal_mpidense_C", MatProductSetFromOptions_Diagonal_Dense));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_diagonal_diagonal_C", MatProductSetFromOptions_Diagonal_Diagonal));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatProductSetFromOptions_anytype_C", MatProductSetFromOptions_Diagonal_Anytype));
  PetscCall(PetscObjectChangeTypeName((PetscObject)A, MATDIAGONAL));
  PetscFunctionReturn(PETSC_SUCCESS);
}
