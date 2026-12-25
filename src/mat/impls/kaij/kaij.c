/*
  Defines the basic matrix operations for the KAIJ  matrix storage format.
  This format is used to evaluate matrices of the form:

    [B \otimes S + A \otimes T]

  where
    S is a dense (p \times q) matrix
    T is a dense (p \times q) matrix
    A is an AIJ  (n \times n) matrix
    B is an AIJ  (n \times n) matrix, or the identity matrix by default

  The resulting matrix is (np \times nq)

  We provide:
     MatMult()
     MatMultAdd()
     MatInvertBlockDiagonal()
  and
     MatCreateKAIJ(Mat,PetscInt,PetscInt,const PetscScalar[],const PetscScalar[],Mat*)

  This single directory handles both the sequential and parallel codes
*/

#include <../src/mat/impls/kaij/kaij.h> /*I "petscmat.h" I*/
#include <../src/mat/utils/freespace.h>
#include <petsc/private/vecimpl.h>

/*@
  MatKAIJGetA - Get the `MATAIJ` matrix `A` describing the first Kronecker term $A \otimes T$ of the `MATKAIJ` matrix

  Not Collective, but if the `MATKAIJ` matrix is parallel, the `MATAIJ` matrix is also parallel

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameter:
. a - the `MATAIJ` matrix `A`

  Level: advanced

  Note:
  The reference count on the `MATAIJ` matrix is not increased so you should not destroy it.

.seealso: [](ch_matrices), `Mat`, `MatCreateKAIJ()`, `MatCreateKAIJAB()`, `MatKAIJGetB()`, `MATKAIJ`, `MATAIJ`
@*/
PetscErrorCode MatKAIJGetA(Mat A, Mat *a)
{
  PetscBool ismpikaij, isseqkaij;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(a, 2);
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATMPIKAIJ, &ismpikaij));
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQKAIJ, &isseqkaij));
  if (ismpikaij == PETSC_TRUE) {
    Mat_MPIKAIJ *b = (Mat_MPIKAIJ *)A->data;

    *a = b->A;
  } else {
    Mat_SeqKAIJ *b = (Mat_SeqKAIJ *)A->data;

    PetscCheck(isseqkaij == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONG, "Matrix passed in is not of type KAIJ");
    *a = b->AIJ;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJGetS - Get the `S` matrix describing the shift action of the `MATKAIJ` matrix

  Logically Collective; the entire `S` is stored and returned independently on all processes.

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameters:
+ m - the number of rows in `S`
. n - the number of columns in `S`
- S - the S matrix, in form of a scalar array in column-major format

  Level: advanced

  Note:
  All output parameters are optional (pass `NULL` if not desired)

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJRestoreS()`, `MatKAIJGetSRead()`, `MatKAIJRestoreSRead()`, `MatCreateKAIJ()`, `MatGetBlockSizes()`
@*/
PetscErrorCode MatKAIJGetS(Mat A, PetscInt *m, PetscInt *n, PetscScalar *S[])
{
  Mat_SeqKAIJ *b;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  b = (Mat_SeqKAIJ *)A->data;
  if (m != NULL) *m = b->p;
  if (n != NULL) *n = b->q;
  if (S != NULL) *S = b->S;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJGetSRead - Get a read-only pointer to the `S` matrix describing the shift action of the `MATKAIJ` matrix

  Not Collective; the entire `S` is stored and returned independently on all processes.

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameters:
+ m - the number of rows in `S`
. n - the number of columns in `S`
- S - the S matrix, in form of a scalar array in column-major format

  Level: advanced

  Note:
  All output parameters are optional (pass `NULL` if not desired)

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetS()`, `MatKAIJRestoreS()`, `MatKAIJRestoreSRead()`, `MatCreateKAIJ()`, `MatGetBlockSizes()`
@*/
PetscErrorCode MatKAIJGetSRead(Mat A, PetscInt *m, PetscInt *n, const PetscScalar *S[])
{
  Mat_SeqKAIJ *b;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  b = (Mat_SeqKAIJ *)A->data;
  if (m != NULL) *m = b->p;
  if (n != NULL) *n = b->q;
  if (S != NULL) *S = b->S;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJRestoreS - Restore array obtained with `MatKAIJGetS()`

  Logically Collective

  Input Parameters:
+ A - the `MATKAIJ` matrix
- S - location of pointer to array obtained with `MatKAIJGetS()`

  Level: advanced

  Notes:
  This routine zeros the array pointer to prevent accidental reuse after it has been restored.
  If `NULL` is passed, it will not attempt to zero the array pointer.

  Every process must restore `S`, because doing so raises the state of the `MATKAIJ` matrix. Before its next use, a
  `MATMPIKAIJ` then rebuilds its cached submatrices locally, and its next `MatMult()` checks, and possibly rebuilds, its
  ghost scatter collectively. Use `MatKAIJGetSRead()`/`MatKAIJRestoreSRead()` to read `S` without raising the state.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetS()`, `MatKAIJGetSRead()`, `MatKAIJRestoreSRead()`
@*/
PetscErrorCode MatKAIJRestoreS(Mat A, PetscScalar *S[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  if (S != NULL) *S = NULL;
  PetscCall(PetscObjectStateIncrease((PetscObject)A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJRestoreSRead - Restore array obtained with `MatKAIJGetSRead()`

  Not Collective

  Input Parameters:
+ A - the `MATKAIJ` matrix
- S - location of pointer to array obtained with `MatKAIJGetSRead()`

  Level: advanced

  Note:
  This routine zeros the array pointer to prevent accidental reuse after it has been restored.
  If `NULL` is passed, it will not attempt to zero the array pointer.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetS()`, `MatKAIJRestoreS()`, `MatKAIJGetSRead()`
@*/
PetscErrorCode MatKAIJRestoreSRead(Mat A, const PetscScalar *S[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  if (S != NULL) *S = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJGetT - Get the transformation matrix `T` associated with the `MATKAIJ` matrix

  Logically Collective; the entire `T` is stored and returned independently on all processes

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameters:
+ m - the number of rows in `T`
. n - the number of columns in `T`
- T - the T matrix, in form of a scalar array in column-major format

  Level: advanced

  Note:
  All output parameters are optional (pass `NULL` if not desired)

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJRestoreT()`, `MatKAIJGetTRead()`, `MatKAIJRestoreTRead()`, `MatCreateKAIJ()`, `MatGetBlockSizes()`
@*/
PetscErrorCode MatKAIJGetT(Mat A, PetscInt *m, PetscInt *n, PetscScalar *T[])
{
  Mat_SeqKAIJ *b;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  b = (Mat_SeqKAIJ *)A->data;
  if (m != NULL) *m = b->p;
  if (n != NULL) *n = b->q;
  if (T != NULL) *T = b->T;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJGetTRead - Get a read-only pointer to the transformation matrix `T` associated with the `MATKAIJ` matrix

  Not Collective; the entire `T` is stored and returned independently on all processes

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameters:
+ m - the number of rows in `T`
. n - the number of columns in `T`
- T - the T matrix, in form of a scalar array in column-major format

  Level: advanced

  Note:
  All output parameters are optional (pass `NULL` if not desired)

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetT()`, `MatKAIJRestoreT()`, `MatKAIJRestoreTRead()`, `MatCreateKAIJ()`, `MatGetBlockSizes()`
@*/
PetscErrorCode MatKAIJGetTRead(Mat A, PetscInt *m, PetscInt *n, const PetscScalar *T[])
{
  Mat_SeqKAIJ *b;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  b = (Mat_SeqKAIJ *)A->data;
  if (m != NULL) *m = b->p;
  if (n != NULL) *n = b->q;
  if (T != NULL) *T = b->T;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJRestoreT - Restore array obtained with `MatKAIJGetT()`

  Logically Collective

  Input Parameters:
+ A - the `MATKAIJ` matrix
- T - location of pointer to array obtained with `MatKAIJGetT()`

  Level: advanced

  Notes:
  This routine zeros the array pointer to prevent accidental reuse after it has been restored.
  If `NULL` is passed, it will not attempt to zero the array pointer.

  Every process must restore `T`, because doing so raises the state of the `MATKAIJ` matrix. Before its next use, a
  `MATMPIKAIJ` then rebuilds its cached submatrices locally, and its next `MatMult()` checks, and possibly rebuilds, its
  ghost scatter collectively. Use `MatKAIJGetTRead()`/`MatKAIJRestoreTRead()` to read `T` without raising the state.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetT()`, `MatKAIJGetTRead()`, `MatKAIJRestoreTRead()`
@*/
PetscErrorCode MatKAIJRestoreT(Mat A, PetscScalar *T[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  if (T != NULL) *T = NULL;
  PetscCall(PetscObjectStateIncrease((PetscObject)A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJRestoreTRead - Restore array obtained with `MatKAIJGetTRead()`

  Not Collective

  Input Parameters:
+ A - the `MATKAIJ` matrix
- T - location of pointer to array obtained with `MatKAIJGetTRead()`

  Level: advanced

  Note:
  This routine zeros the array pointer to prevent accidental reuse after it has been restored.
  If `NULL` is passed, it will not attempt to zero the array pointer.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetT()`, `MatKAIJRestoreT()`, `MatKAIJGetTRead()`
@*/
PetscErrorCode MatKAIJRestoreTRead(Mat A, const PetscScalar *T[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  if (T != NULL) *T = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Record the operand nonzero states that MatAssemblyEnd_KAIJ() compares against
static PetscErrorCode MatKAIJResetOperandNnzState_Private(Mat A)
{
  Mat_SeqKAIJ *kaij = (Mat_SeqKAIJ *)A->data;
  Mat          a, b;

  PetscFunctionBegin;
  PetscCall(MatKAIJGetA(A, &a));
  PetscCall(MatKAIJGetB(A, &b));
  kaij->aijnnzstate = 0;
  kaij->bnnzstate   = 0;
  if (a != NULL) PetscCall(MatGetNonzeroState(a, &kaij->aijnnzstate));
  if (b != NULL) PetscCall(MatGetNonzeroState(b, &kaij->bnnzstate));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Check that B shares the layout of A, and that a replacement operand keeps the layout that MatSetUp() fixed
static PetscErrorCode MatKAIJCheckOperandLayout_Private(Mat A)
{
  Mat_SeqKAIJ *kaij = (Mat_SeqKAIJ *)A->data;
  Mat          a, b;
  PetscBool    rcong, ccong;

  PetscFunctionBegin;
  PetscCall(MatKAIJGetA(A, &a));
  PetscCall(MatKAIJGetB(A, &b));
  if (a != NULL && b != NULL) {
    PetscCall(PetscLayoutSetUp(a->rmap));
    PetscCall(PetscLayoutSetUp(a->cmap));
    PetscCall(PetscLayoutSetUp(b->rmap));
    PetscCall(PetscLayoutSetUp(b->cmap));
    // PetscLayoutCompare() checks the global size and the parallel range, so it returns the same result on every rank
    PetscCall(PetscLayoutCompare(a->rmap, b->rmap, &rcong));
    PetscCall(PetscLayoutCompare(a->cmap, b->cmap, &ccong));
    PetscCheck(rcong == PETSC_TRUE && ccong == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_INCOMP, "The B matrix must share the row and column layout of the A matrix");
  }
  // B is compared against A above, so checking A alone covers both operands
  PetscCheck(a == NULL || A->preallocated == PETSC_FALSE || (A->rmap->n == kaij->p * a->rmap->n && A->cmap->n == kaij->q * a->cmap->n && A->rmap->N == kaij->p * a->rmap->N && A->cmap->N == kaij->q * a->cmap->N), PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_INCOMP, "The operand must keep the layout the %" PetscInt_FMT " x %" PetscInt_FMT " MATKAIJ matrix was set up with; it gives %" PetscInt_FMT " x %" PetscInt_FMT " instead",
             A->rmap->N, A->cmap->N, kaij->p * a->rmap->N, kaij->q * a->cmap->N);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Check that an operand is MATSEQAIJ for a MATSEQKAIJ and MATMPIAIJ for a MATMPIKAIJ
static PetscErrorCode MatKAIJCheckOperandType_Private(Mat A, Mat a)
{
  PetscMPIInt size;
  PetscBool   match;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
  // The operand data is cast to Mat_SeqAIJ or Mat_MPIAIJ, so check the type also in optimized builds
  PetscCall(PetscObjectTypeCompare((PetscObject)a, size == 1 ? MATSEQAIJ : MATMPIAIJ, &match));
  PetscCheck(match == PETSC_TRUE, PetscObjectComm((PetscObject)a), PETSC_ERR_SUP, "MATKAIJ does not support %s as an operand, it requires %s", ((PetscObject)a)->type_name, size == 1 ? MATSEQAIJ : MATMPIAIJ);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJSetA - Set the `MATAIJ` matrix `A` describing the first Kronecker term $A \otimes T$ of the `MATKAIJ` matrix

  Logically Collective; if the `MATAIJ` matrix is parallel, the `MATKAIJ` matrix is also parallel

  Input Parameters:
+ A - the `MATKAIJ` matrix
- a - the `MATAIJ` matrix, of type `MATSEQAIJ` for a `MATSEQKAIJ` and `MATMPIAIJ` for a `MATMPIKAIJ`

  Level: advanced

  Notes:
  This function increases the reference count on the `MATAIJ` matrix, so the user is free to destroy the matrix if it is not needed.

  Changes to the entries of the `MATAIJ` matrix will immediately affect the `MATKAIJ` matrix.

  A previously set `MATAIJ` matrix is released, so the operand may be replaced after the `MATKAIJ` matrix has been set
  up. The replacement need not have the same nonzero structure as the matrix it replaces; a `MATMPIKAIJ` rebuilds its
  ghost scatter whenever the off-diagonal ghost columns change. It must have the same row and column layout, however,
  since the size of the `MATKAIJ` matrix was fixed when it was set up. If a `B` operand has been set with
  `MatKAIJSetB()`, the two operands must still share their off-diagonal ghost columns.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetA()`, `MatKAIJSetB()`, `MatKAIJSetS()`, `MatKAIJSetT()`, `MatCreateKAIJAB()`
@*/
PetscErrorCode MatKAIJSetA(Mat A, Mat a)
{
  PetscMPIInt size;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscValidHeaderSpecific(a, MAT_CLASSID, 2);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  PetscCall(MatKAIJCheckOperandType_Private(A, a));
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
  // Reference before releasing the previous operand, so that resetting the same matrix is safe
  PetscCall(PetscObjectReference((PetscObject)a));
  if (size == 1) {
    Mat_SeqKAIJ *seq = (Mat_SeqKAIJ *)A->data;

    PetscCall(MatDestroy(&seq->AIJ));
    seq->AIJ = a;
  } else {
    Mat_MPIKAIJ *m = (Mat_MPIKAIJ *)A->data;

    PetscCall(MatDestroy(&m->A));
    m->A = a;
  }
  PetscCall(MatKAIJCheckOperandLayout_Private(A));
  PetscCall(PetscObjectStateIncrease((PetscObject)A));
  PetscCall(MatKAIJResetOperandNnzState_Private(A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJSetB - Set the `MATAIJ` matrix `B` describing the second Kronecker term $B \otimes S$ of the `MATKAIJ` matrix

  Logically Collective

  Input Parameters:
+ A - the `MATKAIJ` matrix
- B - the `MATAIJ` matrix, or `NULL` to make the second term $I_n \otimes S$ (the default `MATKAIJ` behavior)

  Level: advanced

  Notes:
  This function increases the reference count on the `MATAIJ` matrix, so the user is free to destroy the matrix if it is not needed.

  `B` must share the row and column layout of the `MATAIJ` matrix set with `MatKAIJSetA()`, and in the `MATMPIKAIJ`
  case it must also share its off-diagonal ghost columns, for example by being assembled from the same `DM`; both
  requirements are enforced.

  A common use for `B` is a mass matrix from a differential-algebraic equation; see `MatCreateKAIJAB()`.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatCreateKAIJAB()`, `MatKAIJGetB()`, `MatKAIJSetA()`, `MatKAIJSetS()`
@*/
PetscErrorCode MatKAIJSetB(Mat A, Mat B)
{
  Mat_SeqKAIJ *a;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  a = (Mat_SeqKAIJ *)A->data;
  if (B != NULL) {
    PetscValidHeaderSpecific(B, MAT_CLASSID, 2);
    PetscCall(MatKAIJCheckOperandType_Private(A, B));
    PetscCall(PetscObjectReference((PetscObject)B));
  }
  PetscCall(MatDestroy(&a->B));
  a->B = B;
  PetscCall(MatKAIJCheckOperandLayout_Private(A));
  // The second operand changed, so the submatrices must be rebuilt even when neither operand has been reassembled
  PetscCall(PetscObjectStateIncrease((PetscObject)A));
  PetscCall(MatKAIJResetOperandNnzState_Private(A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJGetB - Get the `MATAIJ` matrix `B` describing the second Kronecker term $B \otimes S$ of the `MATKAIJ` matrix

  Not Collective, but if the `MATKAIJ` matrix is parallel, the `MATAIJ` matrix is also parallel

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameter:
. B - the `MATAIJ` matrix, or `NULL` if the second term is $I_n \otimes S$

  Level: advanced

  Note:
  The reference count on the `MATAIJ` matrix is not increased so you should not destroy it.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatCreateKAIJAB()`, `MatKAIJSetB()`, `MatKAIJGetA()`
@*/
PetscErrorCode MatKAIJGetB(Mat A, Mat *B)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(B, 2);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  *B = ((Mat_SeqKAIJ *)A->data)->B;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJSetS - Set the `S` matrix describing the shift action of the `MATKAIJ` matrix

  Logically Collective; the entire `S` is stored independently on all processes.

  Input Parameters:
+ A - the `MATKAIJ` matrix
. p - the number of rows in `S`
. q - the number of columns in `S`
- S - the S matrix, in form of a scalar array in column-major format

  Level: advanced

  Notes:
  The dimensions `p` and `q` must match those of the transformation matrix `T` associated with the `MATKAIJ` matrix.

  The `S` matrix is copied, so the user can destroy this array.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetS()`, `MatKAIJSetT()`, `MatKAIJSetA()`
@*/
PetscErrorCode MatKAIJSetS(Mat A, PetscInt p, PetscInt q, const PetscScalar S[])
{
  Mat_SeqKAIJ *a;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  a = (Mat_SeqKAIJ *)A->data;
  PetscCall(PetscFree(a->S));
  if (S != NULL) {
    PetscCall(PetscMalloc1(p * q, &a->S));
    PetscCall(PetscArraycpy(a->S, S, p * q));
  }

  a->p = p;
  a->q = q;
  PetscCall(PetscObjectStateIncrease((PetscObject)A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJGetScaledIdentity - Check if both `S` and `T` are scaled identities and the second operand `B` is the identity.

  Logically Collective.

  Input Parameter:
. A - the `MATKAIJ` matrix

  Output Parameter:
. identity - the Boolean value

  Level: advanced

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetS()`, `MatKAIJGetT()`
@*/
PetscErrorCode MatKAIJGetScaledIdentity(Mat A, PetscBool *identity)
{
  Mat_SeqKAIJ *a;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscAssertPointer(identity, 2);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  a = (Mat_SeqKAIJ *)A->data;
  if (a->B != NULL) { // a general second operand is not a scaled identity
    *identity = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (a->p != a->q) {
    *identity = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
  } else *identity = PETSC_TRUE;
  if (a->isTI == PETSC_FALSE || a->S != NULL) {
    for (PetscInt i = 0; i < a->p && *identity == PETSC_TRUE; i++) {
      for (PetscInt j = 0; j < a->p && *identity == PETSC_TRUE; j++) {
        if (i != j) {
          if (a->S != NULL && PetscAbsScalar(a->S[i + j * a->p]) > PETSC_SMALL) *identity = PETSC_FALSE;
          if (a->T != NULL && PetscAbsScalar(a->T[i + j * a->p]) > PETSC_SMALL) *identity = PETSC_FALSE;
        } else {
          if (a->S != NULL && PetscAbsScalar(a->S[i * (a->p + 1)] - a->S[0]) > PETSC_SMALL) *identity = PETSC_FALSE;
          if (a->T != NULL && PetscAbsScalar(a->T[i * (a->p + 1)] - a->T[0]) > PETSC_SMALL) *identity = PETSC_FALSE;
        }
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatKAIJSetT - Set the transformation matrix `T` associated with the `MATKAIJ` matrix

  Logically Collective; the entire `T` is stored independently on all processes.

  Input Parameters:
+ A - the `MATKAIJ` matrix
. p - the number of rows in `S`
. q - the number of columns in `S`
- T - the `T` matrix, in form of a scalar array in column-major format

  Level: advanced

  Notes:
  The dimensions `p` and `q` must match those of the shift matrix `S` associated with the `MATKAIJ` matrix.

  The `T` matrix is copied, so the user can destroy this array.

.seealso: [](ch_matrices), `Mat`, `MATKAIJ`, `MatKAIJGetT()`, `MatKAIJSetS()`, `MatKAIJSetA()`
@*/
PetscErrorCode MatKAIJSetT(Mat A, PetscInt p, PetscInt q, const PetscScalar T[])
{
  Mat_SeqKAIJ *a;
  PetscBool    isTI = PETSC_FALSE;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  PetscCheckTypeNames(A, MATSEQKAIJ, MATMPIKAIJ);
  a = (Mat_SeqKAIJ *)A->data;
  /* check if T is an identity matrix */
  if (T != NULL && (p == q)) {
    isTI = PETSC_TRUE;
    for (PetscInt i = 0; i < p; i++) {
      for (PetscInt j = 0; j < q; j++) {
        if (i == j) {
          /* diagonal term must be 1 */
          if (T[i + j * p] != 1.0) isTI = PETSC_FALSE;
        } else {
          /* off-diagonal term must be 0 */
          if (T[i + j * p] != 0.0) isTI = PETSC_FALSE;
        }
      }
    }
  }
  a->isTI = isTI;

  PetscCall(PetscFree(a->T));
  if (T != NULL && (isTI == PETSC_FALSE)) {
    PetscCall(PetscMalloc1(p * q, &a->T));
    PetscCall(PetscArraycpy(a->T, T, p * q));
  }

  a->p = p;
  a->q = q;
  PetscCall(PetscObjectStateIncrease((PetscObject)A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDestroy_SeqKAIJ(Mat A)
{
  Mat_SeqKAIJ *b = (Mat_SeqKAIJ *)A->data;

  PetscFunctionBegin;
  PetscCall(MatDestroy(&b->AIJ));
  PetscCall(MatDestroy(&b->B));
  PetscCall(PetscFree(b->S));
  PetscCall(PetscFree(b->T));
  PetscCall(PetscFree(b->ibdiag));
  PetscCall(PetscFree5(b->sor.w, b->sor.y, b->sor.work, b->sor.t, b->sor.arr));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatConvert_seqkaij_seqaij_C", NULL));
  PetscCall(PetscFree(A->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Rebuild the ghost scatter of a MATMPIKAIJ only when the ghost columns of its A operand change
static PetscErrorCode MatKAIJ_build_scatter(Mat A)
{
  Mat_MPIKAIJ *a      = (Mat_MPIKAIJ *)A->data;
  Mat_MPIAIJ  *mpiaij = (Mat_MPIAIJ *)a->A->data;
  IS           from, to;
  Vec          gvec;
  PetscInt     n;
  PetscBool    reusable = PETSC_FALSE;

  PetscFunctionBegin;
  a->scatterstale = PETSC_FALSE;
  PetscCall(VecGetSize(mpiaij->lvec, &n));
  if (a->ctx != NULL && n == a->nghosts) PetscCall(PetscArraycmp(a->ghosts, mpiaij->garray, n, &reusable));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &reusable, 1, MPI_C_BOOL, MPI_LAND, PetscObjectComm((PetscObject)A)));
  if (reusable == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCall(VecScatterDestroy(&a->ctx));
  PetscCall(VecDestroy(&a->w));
  PetscCall(PetscFree(a->ghosts));
  PetscCall(PetscMalloc1(n, &a->ghosts));
  PetscCall(PetscArraycpy(a->ghosts, mpiaij->garray, n));
  a->nghosts = n;

  PetscCall(VecCreate(PETSC_COMM_SELF, &a->w));
  PetscCall(VecSetSizes(a->w, n * a->q, n * a->q));
  PetscCall(VecSetBlockSize(a->w, a->q));
  PetscCall(VecSetType(a->w, VECSEQ));

  /* create two temporary Index sets for build scatter gather */
  PetscCall(ISCreateBlock(PetscObjectComm((PetscObject)a->A), a->q, n, mpiaij->garray, PETSC_COPY_VALUES, &from));
  PetscCall(ISCreateStride(PETSC_COMM_SELF, n * a->q, 0, 1, &to));

  /* create temporary global vector to generate scatter context */
  PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)a->A), a->q, a->q * a->A->cmap->n, a->q * a->A->cmap->N, NULL, &gvec));

  /* generate the scatter context */
  PetscCall(VecScatterCreate(gvec, from, a->w, to, &a->ctx));

  PetscCall(ISDestroy(&from));
  PetscCall(ISDestroy(&to));
  PetscCall(VecDestroy(&gvec));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatKAIJ_build_AIJ_OAIJ(Mat A)
{
  Mat_MPIKAIJ     *a;
  Mat_MPIAIJ      *mpiaij, *mpibij = NULL;
  PetscScalar     *T;
  PetscObjectState state, bstate = 0, kstate;

  PetscFunctionBegin;
  a      = (Mat_MPIKAIJ *)A->data;
  mpiaij = (Mat_MPIAIJ *)a->A->data;
  if (a->B != NULL) mpibij = (Mat_MPIAIJ *)a->B->data;

  // The submatrices hold copies of S and T, and a change to S or T raises the state of the KAIJ matrix
  PetscCall(PetscObjectStateGet((PetscObject)A, &kstate));
  PetscCall(PetscObjectStateGet((PetscObject)a->A, &state));
  if (a->B != NULL) PetscCall(PetscObjectStateGet((PetscObject)a->B, &bstate));
  if (a->AIJ != NULL && state == a->state && kstate == a->kstate && (a->B == NULL || bstate == a->bstate)) {
    /* The existing AIJ and KAIJ members are up-to-date, so simply exit. */
    PetscFunctionReturn(PETSC_SUCCESS);
  } else {
    PetscCall(MatDestroy(&a->AIJ));
    PetscCall(MatDestroy(&a->OAIJ));
    PetscCall(MatDestroy(&a->OB));
    if (a->isTI == PETSC_TRUE) {
      /* If the transformation matrix associated with the parallel matrix A is the identity matrix, then a->T will be NULL.
       * In this case, if we pass a->T directly to the MatCreateKAIJ() calls to create the sequential submatrices, the routine will
       * not be able to tell that transformation matrix should be set to the identity; thus we create a temporary identity matrix
       * to pass in. */
      PetscCall(PetscMalloc1(a->p * a->q, &T));
      for (PetscInt i = 0; i < a->p; i++) {
        for (PetscInt j = 0; j < a->q; j++) {
          if (i == j) T[i + j * a->p] = 1.0;
          else T[i + j * a->p] = 0.0;
        }
      }
    } else T = a->T;
    if (a->B != NULL) {
      PetscInt an, bn;

      // The ghost vectors compared below only exist once each operand has been assembled
      PetscCheck(a->A->assembled == PETSC_TRUE && a->B->assembled == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_ARG_WRONGSTATE, "The A and B matrices must be assembled before the KAIJ matrix is used");
      // B reuses A's ghost scatter, so re-verify the shared ghost columns: either operand may have been reassembled since the last build
      PetscCall(VecGetSize(mpiaij->lvec, &an));
      PetscCall(VecGetSize(mpibij->lvec, &bn));
      PetscCheck(an == bn, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "The B matrix must share the nonzero structure of the A matrix (differing ghost column counts %" PetscInt_FMT " != %" PetscInt_FMT ")", bn, an);
      for (PetscInt g = 0; g < an; g++)
        PetscCheck(mpiaij->garray[g] == mpibij->garray[g], PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "The B matrix must share the off-diagonal ghost columns of the A matrix; assemble B with the same nonzero pattern (e.g. from the same DM)");
      // diagonal block action: (A_diag \otimes T) + (B_diag \otimes S)
      PetscCall(MatCreateKAIJAB(mpiaij->A, mpibij->A, a->p, a->q, a->S, T, &a->AIJ));
      // off-diagonal action of A: (A_offdiag \otimes T)
      PetscCall(MatCreateKAIJ(mpiaij->B, a->p, a->q, NULL, T, &a->OAIJ));
      // off-diagonal action of B: (B_offdiag \otimes S), expressed with S in the transformation slot
      PetscCall(MatCreateKAIJ(mpibij->B, a->p, a->q, NULL, a->S, &a->OB));
    } else {
      PetscCall(MatCreateKAIJ(mpiaij->A, a->p, a->q, a->S, T, &a->AIJ));
      PetscCall(MatCreateKAIJ(mpiaij->B, a->p, a->q, NULL, T, &a->OAIJ));
    }
    if (a->isTI == PETSC_TRUE) PetscCall(PetscFree(T));
    // The ghost columns of A may have changed. MatMultAdd_MPIKAIJ() rebuilds the scatter collectively
    a->scatterstale = PETSC_TRUE;
    a->state        = state;
    a->bstate       = bstate;
    a->kstate       = kstate;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSetUp_KAIJ(Mat A)
{
  PetscMPIInt  size;
  Mat_SeqKAIJ *seqkaij = (Mat_SeqKAIJ *)A->data;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
  PetscCall(MatKAIJCheckOperandLayout_Private(A));
  if (size == 1) {
    PetscCall(MatSetSizes(A, seqkaij->p * seqkaij->AIJ->rmap->n, seqkaij->q * seqkaij->AIJ->cmap->n, seqkaij->p * seqkaij->AIJ->rmap->N, seqkaij->q * seqkaij->AIJ->cmap->N));
    PetscCall(PetscLayoutSetBlockSize(A->rmap, seqkaij->p));
    PetscCall(PetscLayoutSetBlockSize(A->cmap, seqkaij->q));
    PetscCall(PetscLayoutSetUp(A->rmap));
    PetscCall(PetscLayoutSetUp(A->cmap));
  } else {
    Mat_MPIKAIJ *a = (Mat_MPIKAIJ *)A->data;

    // MatKAIJ_build_AIJ_OAIJ() below verifies that B shares the off-diagonal ghost columns of A, which the shared ghost scatter requires
    PetscCall(MatSetSizes(A, a->p * a->A->rmap->n, a->q * a->A->cmap->n, a->p * a->A->rmap->N, a->q * a->A->cmap->N));
    PetscCall(PetscLayoutSetBlockSize(A->rmap, seqkaij->p));
    PetscCall(PetscLayoutSetBlockSize(A->cmap, seqkaij->q));
    PetscCall(PetscLayoutSetUp(A->rmap));
    PetscCall(PetscLayoutSetUp(A->cmap));

    PetscCall(MatKAIJ_build_AIJ_OAIJ(A));
  }

  // Prime the operand nonzero states so MatAssemblyEnd_KAIJ() forwards only genuine post-setup pattern changes
  PetscCall(MatKAIJResetOperandNnzState_Private(A));

  A->assembled = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Raise the nonzero state of the KAIJ matrix when the nonzero pattern of an operand has changed
static PetscErrorCode MatAssemblyEnd_KAIJ(Mat A, MatAssemblyType type)
{
  Mat_SeqKAIJ     *kaij = (Mat_SeqKAIJ *)A->data;
  Mat              a, b;
  PetscObjectState aijnnz = 0, bnnz = 0;

  PetscFunctionBegin;
  if (type == MAT_FLUSH_ASSEMBLY) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(MatKAIJGetA(A, &a));
  PetscCall(MatKAIJGetB(A, &b));
  if (a != NULL) PetscCall(MatGetNonzeroState(a, &aijnnz));
  if (b != NULL) PetscCall(MatGetNonzeroState(b, &bnnz));
  if (aijnnz != kaij->aijnnzstate || bnnz != kaij->bnnzstate) A->nonzerostate++;
  kaij->aijnnzstate = aijnnz;
  kaij->bnnzstate   = bnnz;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatView_KAIJ(Mat A, PetscViewer viewer)
{
  PetscViewerFormat format;
  Mat_SeqKAIJ      *a = (Mat_SeqKAIJ *)A->data;
  Mat               B;
  PetscBool         ismpikaij;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)A, MATMPIKAIJ, &ismpikaij));
  PetscCall(PetscViewerGetFormat(viewer, &format));
  if (format == PETSC_VIEWER_ASCII_INFO || format == PETSC_VIEWER_ASCII_INFO_DETAIL || format == PETSC_VIEWER_ASCII_IMPL) {
    PetscCall(PetscViewerASCIIPrintf(viewer, "S and T have %" PetscInt_FMT " rows and %" PetscInt_FMT " columns\n", a->p, a->q));

    /* Print appropriate details for S. */
    if (a->S == NULL) PetscCall(PetscViewerASCIIPrintf(viewer, "S is NULL\n"));
    else if (format == PETSC_VIEWER_ASCII_IMPL) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "Entries of S are "));
      for (PetscInt i = 0; i < (a->p * a->q); i++) {
        if (PetscDefined(USE_COMPLEX)) PetscCall(PetscViewerASCIIPrintf(viewer, "%18.16e %18.16e ", (double)PetscRealPart(a->S[i]), (double)PetscImaginaryPart(a->S[i])));
        else PetscCall(PetscViewerASCIIPrintf(viewer, "%18.16e ", (double)PetscRealPart(a->S[i])));
      }
      PetscCall(PetscViewerASCIIPrintf(viewer, "\n"));
    }

    /* Print appropriate details for T. */
    if (a->isTI == PETSC_TRUE) PetscCall(PetscViewerASCIIPrintf(viewer, "T is the identity matrix\n"));
    else if (a->T == NULL) PetscCall(PetscViewerASCIIPrintf(viewer, "T is NULL\n"));
    else if (format == PETSC_VIEWER_ASCII_IMPL) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "Entries of T are "));
      for (PetscInt i = 0; i < (a->p * a->q); i++) {
        if (PetscDefined(USE_COMPLEX)) PetscCall(PetscViewerASCIIPrintf(viewer, "%18.16e %18.16e ", (double)PetscRealPart(a->T[i]), (double)PetscImaginaryPart(a->T[i])));
        else PetscCall(PetscViewerASCIIPrintf(viewer, "%18.16e ", (double)PetscRealPart(a->T[i])));
      }
      PetscCall(PetscViewerASCIIPrintf(viewer, "\n"));
    }

    /* Now print details for the A matrix, using its own viewer. */
    PetscCall(PetscViewerASCIIPrintf(viewer, "Now viewing the associated A matrix:\n"));
    if (ismpikaij == PETSC_TRUE) {
      Mat_MPIKAIJ *b = (Mat_MPIKAIJ *)A->data;
      PetscCall(MatView(b->A, viewer));
    } else PetscCall(MatView(a->AIJ, viewer));

    // Print appropriate details for the second operand B
    if (a->B == NULL) PetscCall(PetscViewerASCIIPrintf(viewer, "B is the identity matrix\n"));
    else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "Now viewing the associated B matrix:\n"));
      PetscCall(MatView(a->B, viewer));
    }

  } else {
    /* For all other matrix viewer output formats, simply convert to an AIJ matrix and call MatView() on that. */
    PetscCall(MatConvert(A, MATAIJ, MAT_INITIAL_MATRIX, &B));
    PetscCall(MatView(B, viewer));
    PetscCall(MatDestroy(&B));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDestroy_MPIKAIJ(Mat A)
{
  Mat_MPIKAIJ *b = (Mat_MPIKAIJ *)A->data;

  PetscFunctionBegin;
  PetscCall(MatDestroy(&b->AIJ));
  PetscCall(MatDestroy(&b->OAIJ));
  PetscCall(MatDestroy(&b->OB));
  PetscCall(MatDestroy(&b->A));
  PetscCall(MatDestroy(&b->B));
  PetscCall(VecScatterDestroy(&b->ctx));
  PetscCall(VecDestroy(&b->w));
  PetscCall(PetscFree(b->ghosts));
  PetscCall(PetscFree(b->S));
  PetscCall(PetscFree(b->T));
  PetscCall(PetscFree(b->ibdiag));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatConvert_mpikaij_mpiaij_C", NULL));
  PetscCall(PetscFree(A->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* zz = yy + Axx */
static PetscErrorCode MatMultAdd_SeqKAIJ(Mat A, Vec xx, Vec yy, Vec zz)
{
  Mat_SeqKAIJ       *b = (Mat_SeqKAIJ *)A->data;
  Mat_SeqAIJ        *a = (Mat_SeqAIJ *)b->AIJ->data, *bb = b->B != NULL ? (Mat_SeqAIJ *)b->B->data : NULL;
  const PetscScalar *s = b->S, *t = b->T, *x, *v, *bx, *bv;
  PetscScalar       *y, *sums;
  const PetscInt     m = b->AIJ->rmap->n;
  const PetscInt    *idx, *ii, *bidx, *bii;
  PetscInt           n, jrow, p = b->p, q = b->q;

  PetscFunctionBegin;
  if (yy == NULL) PetscCall(VecSet(zz, 0.0));
  else PetscCall(VecCopy(yy, zz));
  if ((s == NULL) && (t == NULL) && (b->isTI == PETSC_FALSE)) PetscFunctionReturn(PETSC_SUCCESS);

  PetscCall(VecGetArrayRead(xx, &x));
  PetscCall(VecGetArray(zz, &y));
  idx = a->j;
  v   = a->a;
  ii  = a->i;

  if (b->isTI == PETSC_TRUE) {
    for (PetscInt i = 0; i < m; i++) {
      jrow = ii[i];
      n    = ii[i + 1] - jrow;
      sums = y + p * i;
      for (PetscInt j = 0; j < n; j++) {
        for (PetscInt k = 0; k < p; k++) sums[k] += v[jrow + j] * x[q * idx[jrow + j] + k];
      }
    }
    PetscCall(PetscLogFlops(3.0 * (a->nz) * p));
  } else if (t != NULL) {
    for (PetscInt i = 0; i < m; i++) {
      jrow = ii[i];
      n    = ii[i + 1] - jrow;
      sums = y + p * i;
      for (PetscInt j = 0; j < n; j++) {
        for (PetscInt k = 0; k < p; k++) {
          for (PetscInt l = 0; l < q; l++) sums[k] += v[jrow + j] * t[k + l * p] * x[q * idx[jrow + j] + l];
        }
      }
    }
    /* The flop count below assumes that v[jrow+j] is hoisted out (which an optimizing compiler is likely to do),
     * and also that T part is hoisted outside this loop (in exchange for temporary storage) as (A \otimes I) (I \otimes T),
     * so that this multiply doesn't have to be redone for each matrix entry, but just once per column. The latter
     * transformation is much less likely to be applied, but we nonetheless count the minimum flops required. */
    PetscCall(PetscLogFlops((2.0 * p * q - p) * m + 2.0 * p * a->nz));
  }
  if (s != NULL && bb == NULL) { // (I \otimes S): S acts only on the diagonal block
    for (PetscInt i = 0; i < m; i++) {
      sums = y + p * i;
      bx   = x + q * i;
      if (i < b->AIJ->cmap->n) {
        for (PetscInt j = 0; j < q; j++) {
          for (PetscInt k = 0; k < p; k++) sums[k] += s[k + j * p] * bx[j];
        }
      }
    }
    PetscCall(PetscLogFlops(2.0 * m * p * q));
  } else if (s != NULL) { // (B \otimes S): sparse matvec over the rows of B
    bidx = bb->j;
    bv   = bb->a;
    bii  = bb->i;
    for (PetscInt i = 0; i < m; i++) {
      jrow = bii[i];
      n    = bii[i + 1] - jrow;
      sums = y + p * i;
      for (PetscInt j = 0; j < n; j++) {
        for (PetscInt k = 0; k < p; k++) {
          for (PetscInt l = 0; l < q; l++) sums[k] += bv[jrow + j] * s[k + l * p] * x[q * bidx[jrow + j] + l];
        }
      }
    }
    PetscCall(PetscLogFlops((2.0 * p * q - p) * m + 2.0 * p * bb->nz));
  }

  PetscCall(VecRestoreArrayRead(xx, &x));
  PetscCall(VecRestoreArray(zz, &y));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_SeqKAIJ(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAdd_SeqKAIJ(A, xx, NULL, yy));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#include <petsc/private/kernels/blockinvert.h>

static PetscErrorCode MatInvertBlockDiagonal_SeqKAIJ(Mat A, const PetscScalar **values)
{
  Mat_SeqKAIJ       *b = (Mat_SeqKAIJ *)A->data;
  Mat_SeqAIJ        *a = (Mat_SeqAIJ *)b->AIJ->data, *bb = b->B != NULL ? (Mat_SeqAIJ *)b->B->data : NULL;
  const PetscScalar *S = b->S, *T = b->T, *v = a->a, *bv = bb != NULL ? bb->a : NULL;
  const PetscInt     p = b->p, q = b->q, m = b->AIJ->rmap->n;
  const PetscInt    *idx = a->j, *ii = a->i, *bidx = bb != NULL ? bb->j : NULL, *bii = bb != NULL ? bb->i : NULL;
  PetscInt          *v_pivots, dof, dof2;
  PetscObjectState   astate, bstate = 0, kstate;
  PetscScalar        aval, bval;
  PetscScalar       *diag, *v_work;

  PetscFunctionBegin;
  PetscCheck(p == q, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "MATKAIJ: Block size must be square to calculate inverse.");
  PetscCheck(S != NULL || T != NULL || b->isTI == PETSC_TRUE, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "MATKAIJ: Cannot invert a zero matrix.");

  dof  = p;
  dof2 = dof * dof;

  /* Invalidate the cached block-diagonal if the entries of A or B, or the dense blocks S or T, have changed.
     Changes to S and T are signaled by the state of the KAIJ matrix, which MatKAIJRestoreS() and MatKAIJRestoreT() increase. */
  PetscCall(PetscObjectStateGet((PetscObject)A, &kstate));
  PetscCall(PetscObjectStateGet((PetscObject)b->AIJ, &astate));
  if (b->B != NULL) PetscCall(PetscObjectStateGet((PetscObject)b->B, &bstate));
  if (astate != b->ibdiagstate || bstate != b->ibdiagbstate || kstate != b->ibdiagkstate) b->ibdiagvalid = PETSC_FALSE;

  if (b->ibdiagvalid == PETSC_TRUE) {
    if (values != NULL) *values = b->ibdiag;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  // the block size or the operand row count may have changed the size the buffer needs
  if (b->ibdiag != NULL && b->ibdiagcount != dof2 * m) PetscCall(PetscFree(b->ibdiag));
  if (b->ibdiag == NULL) {
    PetscCall(PetscMalloc1(dof2 * m, &b->ibdiag));
    b->ibdiagcount = dof2 * m;
  }
  if (values != NULL) *values = b->ibdiag;
  diag = b->ibdiag;

  PetscCall(PetscMalloc2(dof, &v_work, dof, &v_pivots));
  for (PetscInt i = 0; i < m; i++) {
    // block diagonal for dof i is A_ii * T + B_ii * S (with B_ii = 1 when B is the identity)
    PetscCall(PetscArrayzero(diag, dof2));
    if (S != NULL) {
      if (bb != NULL) {
        bval = 0;
        for (PetscInt j = bii[i]; j < bii[i + 1]; j++)
          if (bidx[j] == i) bval = bv[j];
        for (PetscInt j = 0; j < dof2; j++) diag[j] += bval * S[j];
      } else
        for (PetscInt j = 0; j < dof2; j++) diag[j] += S[j];
    }
    if (b->isTI == PETSC_TRUE) {
      aval = 0;
      for (PetscInt j = ii[i]; j < ii[i + 1]; j++)
        if (idx[j] == i) aval = v[j];
      for (PetscInt j = 0; j < dof; j++) diag[j + dof * j] += aval;
    } else if (T != NULL) {
      aval = 0;
      for (PetscInt j = ii[i]; j < ii[i + 1]; j++)
        if (idx[j] == i) aval = v[j];
      for (PetscInt j = 0; j < dof2; j++) diag[j] += aval * T[j];
    }
    PetscCall(PetscKernel_A_gets_inverse_A(dof, diag, v_pivots, v_work, PETSC_FALSE, NULL));
    diag += dof2;
  }
  PetscCall(PetscFree2(v_work, v_pivots));

  b->ibdiagvalid  = PETSC_TRUE;
  b->ibdiagstate  = astate;
  b->ibdiagbstate = bstate;
  b->ibdiagkstate = kstate;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonalBlock_MPIKAIJ(Mat A, Mat *B)
{
  Mat_MPIKAIJ *kaij = (Mat_MPIKAIJ *)A->data;

  PetscFunctionBegin;
  PetscCall(MatKAIJ_build_AIJ_OAIJ(A)); // A rebuild replaces b->AIJ, so do it before b->AIJ is returned
  *B = kaij->AIJ;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatConvert_KAIJ_AIJ(Mat A, MatType newtype, MatReuse reuse, Mat *newmat)
{
  Mat_SeqKAIJ    *a = (Mat_SeqKAIJ *)A->data;
  Mat             AIJ, OAIJ, B;
  PetscInt       *d_nnz, *o_nnz = NULL, nz, m, d;
  const PetscInt  p = a->p, q = a->q;
  PetscBool       ismpikaij, diagDense;
  const PetscInt *aijdiag;

  PetscFunctionBegin;
  PetscCheck(a->B == NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "MATKAIJ: MatConvert() is not implemented for a KAIJ matrix with a general second operand B");
  if (reuse != MAT_REUSE_MATRIX) {
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATMPIKAIJ, &ismpikaij));
    if (ismpikaij == PETSC_TRUE) {
      Mat_MPIKAIJ *b = (Mat_MPIKAIJ *)A->data;
      AIJ            = ((Mat_SeqKAIJ *)b->AIJ->data)->AIJ;
      OAIJ           = ((Mat_SeqKAIJ *)b->OAIJ->data)->AIJ;
    } else {
      AIJ  = a->AIJ;
      OAIJ = NULL;
    }
    PetscCall(MatCreate(PetscObjectComm((PetscObject)A), &B));
    PetscCall(MatSetSizes(B, A->rmap->n, A->cmap->n, A->rmap->N, A->cmap->N));
    PetscCall(MatSetType(B, MATAIJ));
    PetscCall(MatGetSize(AIJ, &m, NULL));

    /*
      Determine the first row of A with missing diagonal and assume all successive rows also have a missing diagonal
    */
    PetscCall(MatGetDiagonalMarkers_SeqAIJ(AIJ, &aijdiag, &diagDense));
    if (diagDense == PETSC_TRUE || a->S == NULL) d = m;
    else {
      Mat_SeqAIJ *aij = (Mat_SeqAIJ *)AIJ->data;

      for (d = 0; d < m; d++) {
        if (aijdiag[d] == aij->i[d + 1]) break;
      }
    }
    PetscCall(PetscMalloc1(m * p, &d_nnz));
    for (PetscInt i = 0; i < m; ++i) {
      PetscCall(MatGetRow_SeqAIJ(AIJ, i, &nz, NULL, NULL));
      for (PetscInt j = 0; j < p; ++j) d_nnz[i * p + j] = nz * q + (i >= d) * q;
      PetscCall(MatRestoreRow_SeqAIJ(AIJ, i, &nz, NULL, NULL));
    }
    if (OAIJ != NULL) {
      PetscCall(PetscMalloc1(m * p, &o_nnz));
      for (PetscInt i = 0; i < m; ++i) {
        PetscCall(MatGetRow_SeqAIJ(OAIJ, i, &nz, NULL, NULL));
        for (PetscInt j = 0; j < p; ++j) o_nnz[i * p + j] = nz * q;
        PetscCall(MatRestoreRow_SeqAIJ(OAIJ, i, &nz, NULL, NULL));
      }
      PetscCall(MatMPIAIJSetPreallocation(B, 0, d_nnz, 0, o_nnz));
    } else PetscCall(MatSeqAIJSetPreallocation(B, 0, d_nnz));
    PetscCall(PetscFree(d_nnz));
    PetscCall(PetscFree(o_nnz));
  } else B = *newmat;
  PetscCall(MatConvert_Basic(A, newtype, MAT_REUSE_MATRIX, &B));
  if (reuse == MAT_INPLACE_MATRIX) PetscCall(MatHeaderReplace(A, &B));
  else *newmat = B;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatSOR_SeqKAIJ(Mat A, Vec bb, PetscReal omega, MatSORType flag, PetscReal fshift, PetscInt its, PetscInt lits, Vec xx)
{
  Mat_SeqKAIJ       *kaij = (Mat_SeqKAIJ *)A->data;
  Mat_SeqAIJ        *a    = (Mat_SeqAIJ *)kaij->AIJ->data;
  const PetscScalar *aa = a->a, *T = kaij->T, *v;
  const PetscInt     m = kaij->AIJ->rmap->n, *ai = a->i, *aj = a->j, p = kaij->p, q = kaij->q, *diag, *vi;
  const PetscScalar *b, *xb, *idiag;
  PetscScalar       *x, *work, *workt, *w, *y, *arr, *t, *arrt;
  PetscInt           i2, bs, bs2, nz;

  PetscFunctionBegin;
  PetscCheck(kaij->B == NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "MATKAIJ: MatSOR() is not implemented for a KAIJ matrix with a general second operand B");
  its = its * lits;
  PetscCheck(!(flag & SOR_EISENSTAT), PETSC_COMM_SELF, PETSC_ERR_SUP, "No support yet for Eisenstat");
  PetscCheck(its > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Relaxation requires global its %" PetscInt_FMT " and local its %" PetscInt_FMT " both positive", its, lits);
  PetscCheck(!fshift, PETSC_COMM_SELF, PETSC_ERR_SUP, "No support for diagonal shift");
  PetscCheck(!(flag & SOR_APPLY_UPPER) && !(flag & SOR_APPLY_LOWER), PETSC_COMM_SELF, PETSC_ERR_SUP, "No support for applying upper or lower triangular parts");
  PetscCheck(p == q, PETSC_COMM_SELF, PETSC_ERR_SUP, "MatSOR for KAIJ: No support for non-square dense blocks");
  bs  = p;
  bs2 = bs * bs;

  if (!m) PetscFunctionReturn(PETSC_SUCCESS);

  // Call unconditionally: the routine returns the cached block diagonal when it is still valid and recomputes it when the operands have changed
  PetscCall(MatInvertBlockDiagonal_SeqKAIJ(A, NULL));
  idiag = kaij->ibdiag;
  PetscCall(MatGetDiagonalMarkers_SeqAIJ(kaij->AIJ, &diag, NULL));

  if (kaij->sor.setup == PETSC_FALSE) {
    PetscCall(PetscMalloc5(bs, &kaij->sor.w, bs, &kaij->sor.y, m * bs, &kaij->sor.work, m * bs, &kaij->sor.t, m * bs2, &kaij->sor.arr));
    kaij->sor.setup = PETSC_TRUE;
  }
  y    = kaij->sor.y;
  w    = kaij->sor.w;
  work = kaij->sor.work;
  t    = kaij->sor.t;
  arr  = kaij->sor.arr;

  PetscCall(VecGetArray(xx, &x));
  PetscCall(VecGetArrayRead(bb, &b));

  if (flag & SOR_ZERO_INITIAL_GUESS) {
    if (flag & SOR_FORWARD_SWEEP || flag & SOR_LOCAL_FORWARD_SWEEP) {
      PetscKernel_w_gets_Ar_times_v(bs, bs, b, idiag, x); /* x[0:bs] <- D^{-1} b[0:bs] */
      PetscCall(PetscArraycpy(t, b, bs));
      i2 = bs;
      idiag += bs2;
      for (PetscInt i = 1; i < m; i++) {
        v  = aa + ai[i];
        vi = aj + ai[i];
        nz = diag[i] - ai[i];

        if (T != NULL) { /* b - T (Arow * x) */
          PetscCall(PetscArrayzero(w, bs));
          for (PetscInt j = 0; j < nz; j++) {
            for (PetscInt k = 0; k < bs; k++) w[k] -= v[j] * x[vi[j] * bs + k];
          }
          PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs, w, T, &t[i2]);
          for (PetscInt k = 0; k < bs; k++) t[i2 + k] += b[i2 + k];
        } else if (kaij->isTI == PETSC_TRUE) {
          PetscCall(PetscArraycpy(t + i2, b + i2, bs));
          for (PetscInt j = 0; j < nz; j++) {
            for (PetscInt k = 0; k < bs; k++) t[i2 + k] -= v[j] * x[vi[j] * bs + k];
          }
        } else PetscCall(PetscArraycpy(t + i2, b + i2, bs));

        PetscKernel_w_gets_Ar_times_v(bs, bs, t + i2, idiag, y);
        for (PetscInt j = 0; j < bs; j++) x[i2 + j] = omega * y[j];

        idiag += bs2;
        i2 += bs;
      }
      /* for logging purposes assume number of nonzero in lower half is 1/2 of total */
      PetscCall(PetscLogFlops(1.0 * bs2 * a->nz));
      xb = t;
    } else xb = b;
    if (flag & SOR_BACKWARD_SWEEP || flag & SOR_LOCAL_BACKWARD_SWEEP) {
      idiag = kaij->ibdiag + bs2 * (m - 1);
      i2    = bs * (m - 1);
      PetscCall(PetscArraycpy(w, xb + i2, bs));
      PetscKernel_w_gets_Ar_times_v(bs, bs, w, idiag, x + i2);
      i2 -= bs;
      idiag -= bs2;
      for (PetscInt i = m - 2; i >= 0; i--) {
        v  = aa + diag[i] + 1;
        vi = aj + diag[i] + 1;
        nz = ai[i + 1] - diag[i] - 1;

        if (T != NULL) { /* FIXME: This branch untested */
          PetscCall(PetscArraycpy(w, xb + i2, bs));
          /* copy all rows of x that are needed into contiguous space */
          workt = work;
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(workt, x + bs * (*vi++), bs));
            workt += bs;
          }
          arrt = arr;
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(arrt, T, bs2));
            for (PetscInt k = 0; k < bs2; k++) arrt[k] *= v[j];
            arrt += bs2;
          }
          PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
        } else if (kaij->isTI == PETSC_TRUE) {
          PetscCall(PetscArraycpy(w, t + i2, bs));
          for (PetscInt j = 0; j < nz; j++) {
            for (PetscInt k = 0; k < bs; k++) w[k] -= v[j] * x[vi[j] * bs + k];
          }
        }

        PetscKernel_w_gets_Ar_times_v(bs, bs, w, idiag, y); /* RHS incorrect for omega != 1.0 */
        for (PetscInt j = 0; j < bs; j++) x[i2 + j] = (1.0 - omega) * x[i2 + j] + omega * y[j];

        idiag -= bs2;
        i2 -= bs;
      }
      PetscCall(PetscLogFlops(1.0 * bs2 * (a->nz)));
    }
    its--;
  }
  while (its--) { /* FIXME: This branch not updated */
    if (flag & SOR_FORWARD_SWEEP || flag & SOR_LOCAL_FORWARD_SWEEP) {
      i2    = 0;
      idiag = kaij->ibdiag;
      for (PetscInt i = 0; i < m; i++) {
        PetscCall(PetscArraycpy(w, b + i2, bs));

        v     = aa + ai[i];
        vi    = aj + ai[i];
        nz    = diag[i] - ai[i];
        workt = work;
        for (PetscInt j = 0; j < nz; j++) {
          PetscCall(PetscArraycpy(workt, x + bs * (*vi++), bs));
          workt += bs;
        }
        arrt = arr;
        if (T != NULL) {
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(arrt, T, bs2));
            for (PetscInt k = 0; k < bs2; k++) arrt[k] *= v[j];
            arrt += bs2;
          }
          PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
        } else if (kaij->isTI == PETSC_TRUE) {
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArrayzero(arrt, bs2));
            for (PetscInt k = 0; k < bs; k++) arrt[k + bs * k] = v[j];
            arrt += bs2;
          }
          PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
        }
        PetscCall(PetscArraycpy(t + i2, w, bs));

        v     = aa + diag[i] + 1;
        vi    = aj + diag[i] + 1;
        nz    = ai[i + 1] - diag[i] - 1;
        workt = work;
        for (PetscInt j = 0; j < nz; j++) {
          PetscCall(PetscArraycpy(workt, x + bs * (*vi++), bs));
          workt += bs;
        }
        arrt = arr;
        if (T != NULL) {
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(arrt, T, bs2));
            for (PetscInt k = 0; k < bs2; k++) arrt[k] *= v[j];
            arrt += bs2;
          }
          PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
        } else if (kaij->isTI == PETSC_TRUE) {
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArrayzero(arrt, bs2));
            for (PetscInt k = 0; k < bs; k++) arrt[k + bs * k] = v[j];
            arrt += bs2;
          }
          PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
        }

        PetscKernel_w_gets_Ar_times_v(bs, bs, w, idiag, y);
        for (PetscInt j = 0; j < bs; j++) *(x + i2 + j) = (1.0 - omega) * *(x + i2 + j) + omega * *(y + j);

        idiag += bs2;
        i2 += bs;
      }
      xb = t;
    } else xb = b;
    if (flag & SOR_BACKWARD_SWEEP || flag & SOR_LOCAL_BACKWARD_SWEEP) {
      idiag = kaij->ibdiag + bs2 * (m - 1);
      i2    = bs * (m - 1);
      if (xb == b) {
        for (PetscInt i = m - 1; i >= 0; i--) {
          PetscCall(PetscArraycpy(w, b + i2, bs));

          v     = aa + ai[i];
          vi    = aj + ai[i];
          nz    = diag[i] - ai[i];
          workt = work;
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(workt, x + bs * (*vi++), bs));
            workt += bs;
          }
          arrt = arr;
          if (T != NULL) {
            for (PetscInt j = 0; j < nz; j++) {
              PetscCall(PetscArraycpy(arrt, T, bs2));
              for (PetscInt k = 0; k < bs2; k++) arrt[k] *= v[j];
              arrt += bs2;
            }
            PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
          } else if (kaij->isTI == PETSC_TRUE) {
            for (PetscInt j = 0; j < nz; j++) {
              PetscCall(PetscArrayzero(arrt, bs2));
              for (PetscInt k = 0; k < bs; k++) arrt[k + bs * k] = v[j];
              arrt += bs2;
            }
            PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
          }

          v     = aa + diag[i] + 1;
          vi    = aj + diag[i] + 1;
          nz    = ai[i + 1] - diag[i] - 1;
          workt = work;
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(workt, x + bs * (*vi++), bs));
            workt += bs;
          }
          arrt = arr;
          if (T != NULL) {
            for (PetscInt j = 0; j < nz; j++) {
              PetscCall(PetscArraycpy(arrt, T, bs2));
              for (PetscInt k = 0; k < bs2; k++) arrt[k] *= v[j];
              arrt += bs2;
            }
            PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
          } else if (kaij->isTI == PETSC_TRUE) {
            for (PetscInt j = 0; j < nz; j++) {
              PetscCall(PetscArrayzero(arrt, bs2));
              for (PetscInt k = 0; k < bs; k++) arrt[k + bs * k] = v[j];
              arrt += bs2;
            }
            PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
          }

          PetscKernel_w_gets_Ar_times_v(bs, bs, w, idiag, y);
          for (PetscInt j = 0; j < bs; j++) *(x + i2 + j) = (1.0 - omega) * *(x + i2 + j) + omega * *(y + j);
        }
      } else {
        for (PetscInt i = m - 1; i >= 0; i--) {
          PetscCall(PetscArraycpy(w, xb + i2, bs));
          v     = aa + diag[i] + 1;
          vi    = aj + diag[i] + 1;
          nz    = ai[i + 1] - diag[i] - 1;
          workt = work;
          for (PetscInt j = 0; j < nz; j++) {
            PetscCall(PetscArraycpy(workt, x + bs * (*vi++), bs));
            workt += bs;
          }
          arrt = arr;
          if (T != NULL) {
            for (PetscInt j = 0; j < nz; j++) {
              PetscCall(PetscArraycpy(arrt, T, bs2));
              for (PetscInt k = 0; k < bs2; k++) arrt[k] *= v[j];
              arrt += bs2;
            }
            PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
          } else if (kaij->isTI == PETSC_TRUE) {
            for (PetscInt j = 0; j < nz; j++) {
              PetscCall(PetscArrayzero(arrt, bs2));
              for (PetscInt k = 0; k < bs; k++) arrt[k + bs * k] = v[j];
              arrt += bs2;
            }
            PetscKernel_w_gets_w_minus_Ar_times_v(bs, bs * nz, w, arr, work);
          }
          PetscKernel_w_gets_Ar_times_v(bs, bs, w, idiag, y);
          for (PetscInt j = 0; j < bs; j++) *(x + i2 + j) = (1.0 - omega) * *(x + i2 + j) + omega * *(y + j);
        }
      }
      PetscCall(PetscLogFlops(1.0 * bs2 * (a->nz)));
    }
  }

  PetscCall(VecRestoreArray(xx, &x));
  PetscCall(VecRestoreArrayRead(bb, &b));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*===================================================================================*/

static PetscErrorCode MatMultAdd_MPIKAIJ(Mat A, Vec xx, Vec yy, Vec zz)
{
  Mat_MPIKAIJ *b = (Mat_MPIKAIJ *)A->data;

  PetscFunctionBegin;
  if (yy == NULL) PetscCall(VecSet(zz, 0.0));
  else PetscCall(VecCopy(yy, zz));
  PetscCall(MatKAIJ_build_AIJ_OAIJ(A)); /* Ensure b->AIJ, b->OAIJ and b->OB are up to date. */
  if (b->scatterstale == PETSC_TRUE) PetscCall(MatKAIJ_build_scatter(A));
  /* start the scatter */
  PetscCall(VecScatterBegin(b->ctx, xx, b->w, INSERT_VALUES, SCATTER_FORWARD));
  PetscUseTypeMethod(b->AIJ, multadd, xx, zz, zz);
  PetscCall(VecScatterEnd(b->ctx, xx, b->w, INSERT_VALUES, SCATTER_FORWARD));
  PetscUseTypeMethod(b->OAIJ, multadd, b->w, zz, zz);
  // B shares A's nonzero structure, so it reuses the same ghost values in b->w
  if (b->OB != NULL) PetscUseTypeMethod(b->OB, multadd, b->w, zz, zz);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatMult_MPIKAIJ(Mat A, Vec xx, Vec yy)
{
  PetscFunctionBegin;
  PetscCall(MatMultAdd_MPIKAIJ(A, xx, NULL, yy));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Return a copy owned by this matrix, because a rebuild of b->AIJ frees the buffer of the submatrix
static PetscErrorCode MatInvertBlockDiagonal_MPIKAIJ(Mat A, const PetscScalar **values)
{
  Mat_MPIKAIJ       *b = (Mat_MPIKAIJ *)A->data;
  const PetscScalar *diag;
  PetscInt           nb;

  PetscFunctionBegin;
  PetscCall(MatKAIJ_build_AIJ_OAIJ(A)); /* Ensure b->AIJ is up to date. */
  PetscUseTypeMethod(b->AIJ, invertblockdiagonal, &diag);
  nb = b->p * b->p * b->A->rmap->n; // MatInvertBlockDiagonal_SeqKAIJ() requires p == q
  // the block size or the operand row count may have changed the size the buffer needs
  if (b->ibdiag != NULL && b->ibdiagcount != nb) PetscCall(PetscFree(b->ibdiag));
  if (b->ibdiag == NULL) {
    PetscCall(PetscMalloc1(nb, &b->ibdiag));
    b->ibdiagcount = nb;
  }
  PetscCall(PetscArraycpy(b->ibdiag, diag, nb));
  if (values != NULL) *values = b->ibdiag;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetRow_SeqKAIJ(Mat A, PetscInt row, PetscInt *ncols, PetscInt **cols, PetscScalar **values)
{
  Mat_SeqKAIJ *b    = (Mat_SeqKAIJ *)A->data;
  PetscBool    diag = PETSC_FALSE;
  PetscInt     nzaij, nz, *colsaij, *idx, p = b->p, q = b->q, r = row / p, s = row % p, c;
  PetscScalar *vaij, *v, *S = b->S, *T = b->T;

  PetscFunctionBegin;
  PetscCheck(b->B == NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "MATKAIJ: MatGetRow() is not implemented for a KAIJ matrix with a general second operand B");
  PetscCheck(b->getrowactive == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Already active");
  b->getrowactive = PETSC_TRUE;
  PetscCheck(row >= 0 && row < A->rmap->n, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Row %" PetscInt_FMT " out of range", row);

  if ((S == NULL) && (T == NULL) && (b->isTI == PETSC_FALSE)) {
    if (ncols != NULL) *ncols = 0;
    if (cols != NULL) *cols = NULL;
    if (values != NULL) *values = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  if (T != NULL || b->isTI == PETSC_TRUE) {
    PetscCall(MatGetRow_SeqAIJ(b->AIJ, r, &nzaij, &colsaij, &vaij));
    c = nzaij;
    for (PetscInt i = 0; i < nzaij; i++) {
      /* check if this row contains a diagonal entry */
      if (colsaij[i] == r) {
        diag = PETSC_TRUE;
        c    = i;
      }
    }
  } else nzaij = c = 0;

  /* calculate size of row */
  nz = 0;
  if (S != NULL) nz += q;
  if (T != NULL || b->isTI == PETSC_TRUE) nz += (diag == PETSC_TRUE && S != NULL ? (nzaij - 1) * q : nzaij * q);

  if (cols != NULL || values != NULL) {
    PetscCall(PetscMalloc2(nz, &idx, nz, &v));
    for (PetscInt i = 0; i < q; i++) {
      /* We need to initialize the v[i] to zero to handle the case in which T is NULL (not the identity matrix). */
      v[i] = 0.0;
    }
    if (b->isTI == PETSC_TRUE) {
      for (PetscInt i = 0; i < nzaij; i++) {
        for (PetscInt j = 0; j < q; j++) {
          idx[i * q + j] = colsaij[i] * q + j;
          v[i * q + j]   = (j == s ? vaij[i] : 0);
        }
      }
    } else if (T != NULL) {
      for (PetscInt i = 0; i < nzaij; i++) {
        for (PetscInt j = 0; j < q; j++) {
          idx[i * q + j] = colsaij[i] * q + j;
          v[i * q + j]   = vaij[i] * T[s + j * p];
        }
      }
    }
    if (S != NULL) {
      for (PetscInt j = 0; j < q; j++) {
        idx[c * q + j] = r * q + j;
        v[c * q + j] += S[s + j * p];
      }
    }
  }

  if (ncols != NULL) *ncols = nz;
  if (cols != NULL) *cols = idx;
  if (values != NULL) *values = v;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatRestoreRow_SeqKAIJ(Mat A, PetscInt row, PetscInt *nz, PetscInt **idx, PetscScalar **v)
{
  PetscFunctionBegin;
  PetscCall(PetscFree2(*idx, *v));
  ((Mat_SeqKAIJ *)A->data)->getrowactive = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetRow_MPIKAIJ(Mat A, PetscInt row, PetscInt *ncols, PetscInt **cols, PetscScalar **values)
{
  Mat_MPIKAIJ   *b      = (Mat_MPIKAIJ *)A->data;
  Mat            AIJ    = b->A, MatAIJ, MatOAIJ;
  PetscBool      diag   = PETSC_FALSE;
  const PetscInt rstart = A->rmap->rstart, rend = A->rmap->rend, p = b->p, q = b->q, *garray;
  PetscInt       nz, *idx, ncolsaij = 0, ncolsoaij = 0, *colsaij, *colsoaij, r, s, c, lrow;
  PetscScalar   *v, *vals, *ovals, *S = b->S, *T = b->T;

  PetscFunctionBegin;
  PetscCheck(b->B == NULL, PetscObjectComm((PetscObject)A), PETSC_ERR_SUP, "MATKAIJ: MatGetRow() is not implemented for a KAIJ matrix with a general second operand B");
  PetscCall(MatKAIJ_build_AIJ_OAIJ(A)); /* Ensure b->AIJ and b->OAIJ are up to date. */
  MatAIJ  = ((Mat_SeqKAIJ *)b->AIJ->data)->AIJ;
  MatOAIJ = ((Mat_SeqKAIJ *)b->OAIJ->data)->AIJ;
  PetscCheck(b->getrowactive == PETSC_FALSE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Already active");
  b->getrowactive = PETSC_TRUE;
  PetscCheck(row >= rstart && row < rend, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Only local rows");
  lrow = row - rstart;

  if ((S == NULL) && (T == NULL) && (b->isTI == PETSC_FALSE)) {
    if (ncols != NULL) *ncols = 0;
    if (cols != NULL) *cols = NULL;
    if (values != NULL) *values = NULL;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  r = lrow / p;
  s = lrow % p;

  if (T != NULL || b->isTI == PETSC_TRUE) {
    PetscCall(MatMPIAIJGetSeqAIJ(AIJ, NULL, NULL, &garray));
    PetscCall(MatGetRow_SeqAIJ(MatAIJ, lrow / p, &ncolsaij, &colsaij, &vals));
    PetscCall(MatGetRow_SeqAIJ(MatOAIJ, lrow / p, &ncolsoaij, &colsoaij, &ovals));

    c = ncolsaij + ncolsoaij;
    for (PetscInt i = 0; i < ncolsaij; i++) {
      /* check if this row contains a diagonal entry */
      if (colsaij[i] == r) {
        diag = PETSC_TRUE;
        c    = i;
      }
    }
  } else c = 0;

  /* calculate size of row */
  nz = 0;
  if (S != NULL) nz += q;
  if (T != NULL || b->isTI == PETSC_TRUE) nz += (diag == PETSC_TRUE && S != NULL ? (ncolsaij + ncolsoaij - 1) * q : (ncolsaij + ncolsoaij) * q);

  if (cols != NULL || values != NULL) {
    PetscCall(PetscMalloc2(nz, &idx, nz, &v));
    for (PetscInt i = 0; i < q; i++) {
      /* We need to initialize the v[i] to zero to handle the case in which T is NULL (not the identity matrix). */
      v[i] = 0.0;
    }
    if (b->isTI == PETSC_TRUE) {
      for (PetscInt i = 0; i < ncolsaij; i++) {
        for (PetscInt j = 0; j < q; j++) {
          idx[i * q + j] = (colsaij[i] + rstart / p) * q + j;
          v[i * q + j]   = (j == s ? vals[i] : 0.0);
        }
      }
      for (PetscInt i = 0; i < ncolsoaij; i++) {
        for (PetscInt j = 0; j < q; j++) {
          idx[(i + ncolsaij) * q + j] = garray[colsoaij[i]] * q + j;
          v[(i + ncolsaij) * q + j]   = (j == s ? ovals[i] : 0.0);
        }
      }
    } else if (T != NULL) {
      for (PetscInt i = 0; i < ncolsaij; i++) {
        for (PetscInt j = 0; j < q; j++) {
          idx[i * q + j] = (colsaij[i] + rstart / p) * q + j;
          v[i * q + j]   = vals[i] * T[s + j * p];
        }
      }
      for (PetscInt i = 0; i < ncolsoaij; i++) {
        for (PetscInt j = 0; j < q; j++) {
          idx[(i + ncolsaij) * q + j] = garray[colsoaij[i]] * q + j;
          v[(i + ncolsaij) * q + j]   = ovals[i] * T[s + j * p];
        }
      }
    }
    if (S != NULL) {
      for (PetscInt j = 0; j < q; j++) {
        idx[c * q + j] = (r + rstart / p) * q + j;
        v[c * q + j] += S[s + j * p];
      }
    }
  }

  if (ncols != NULL) *ncols = nz;
  if (cols != NULL) *cols = idx;
  if (values != NULL) *values = v;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatRestoreRow_MPIKAIJ(Mat A, PetscInt row, PetscInt *nz, PetscInt **idx, PetscScalar **v)
{
  PetscFunctionBegin;
  PetscCall(PetscFree2(*idx, *v));
  ((Mat_SeqKAIJ *)A->data)->getrowactive = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatCreateSubMatrix_KAIJ(Mat mat, IS isrow, IS iscol, MatReuse cll, Mat *newmat)
{
  Mat A;

  PetscFunctionBegin;
  PetscCall(MatConvert(mat, MATAIJ, MAT_INITIAL_MATRIX, &A));
  PetscCall(MatCreateSubMatrix(A, isrow, iscol, cll, newmat));
  PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateKAIJ - Creates a matrix of type `MATKAIJ`.

  Collective

  Input Parameters:
+ A - the `MATAIJ` matrix
. p - number of rows in `S` and `T`
. q - number of columns in `S` and `T`
. S - the `S` matrix (can be `NULL`), stored as a `PetscScalar` array (column-major)
- T - the `T` matrix (can be `NULL`), stored as a `PetscScalar` array (column-major)

  Output Parameter:
. kaij - the new `MATKAIJ` matrix

  Level: advanced

  Notes:
  The created matrix is of the following form\:
.vb
    [I \otimes S + A \otimes T]
.ve
  where
.vb
  S is a dense (p \times q) matrix
  T is a dense (p \times q) matrix
  A is a `MATAIJ`  (n \times n) matrix
  I is the identity matrix
.ve
  The resulting matrix is (np \times nq)

  `S` and `T` are always stored independently on all processes as `PetscScalar` arrays in
  column-major format.

  This function increases the reference count on the `MATAIJ` matrix, so the user is free to destroy the matrix if it is not needed.

  Changes to the entries of the `MATAIJ` matrix will immediately affect the `MATKAIJ` matrix, so `MatMult()` and the other operations
  always use the current entries. Reassembling an operand does not, however, raise the object state of the `MATKAIJ` matrix itself, and
  a `PC` decides whether to rebuild from that state, so follow the reassembly with `MatAssemblyBegin()`/`MatAssemblyEnd()` on the
  `MATKAIJ` matrix, exactly as for any other matrix handed to a `KSP`; otherwise the preconditioner is reused unchanged. Assembling the
  `MATKAIJ` matrix forwards the operands' nonzero states to it, so a `PC` sees a changed nonzero pattern only when an operand's pattern
  actually changed. Changing `S` or `T` with `MatKAIJSetS()`, `MatKAIJSetT()`, or `MatKAIJRestoreS()`/`MatKAIJRestoreT()` raises the
  state on its own.

  Developer Notes:
  In the `MATMPIKAIJ` case, the internal 'AIJ' and 'OAIJ' sequential KAIJ matrices are kept up to date by tracking the object state
  of the A matrix that describes the blockwise action of the `MATMPIKAIJ` matrix and, if the object state has changed, lazily
  rebuilding 'AIJ' and 'OAIJ' just before executing operations with the `MATMPIKAIJ` matrix. If new types of operations are added,
  routines implementing those must also ensure these are rebuilt when needed (by calling the internal MatKAIJ_build_AIJ_OAIJ() routine).
  That rebuild is local. It only marks the ghost scatter stale, and the next `MatMult()` checks, and possibly rebuilds, the
  scatter collectively.

.seealso: [](ch_matrices), `Mat`, `MatCreateKAIJAB()`, `MatKAIJSetA()`, `MatKAIJSetS()`, `MatKAIJSetT()`, `MatKAIJGetA()`, `MatKAIJGetS()`, `MatKAIJGetT()`, `MATKAIJ`
@*/
PetscErrorCode MatCreateKAIJ(Mat A, PetscInt p, PetscInt q, const PetscScalar S[], const PetscScalar T[], Mat *kaij)
{
  PetscFunctionBegin;
  PetscCall(MatCreateKAIJAB(A, NULL, p, q, S, T, kaij));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  MatCreateKAIJAB - Creates a matrix of type `MATKAIJ` with a general second Kronecker operand.

  Collective

  Input Parameters:
+ A - the `MATAIJ` matrix
. B - the second `MATAIJ` matrix (can be `NULL`, in which case it is treated as the identity, and this is equivalent to `MatCreateKAIJ()`)
. p - number of rows in `S` and `T`
. q - number of columns in `S` and `T`
. S - the `S` matrix (can be `NULL`), stored as a `PetscScalar` array (column-major)
- T - the `T` matrix (can be `NULL`), stored as a `PetscScalar` array (column-major)

  Output Parameter:
. kaij - the new `MATKAIJ` matrix

  Level: advanced

  Notes:
  The created matrix is of the following form\:
.vb
    [B \otimes S + A \otimes T]
.ve
  where
.vb
  S is a dense (p \times q) matrix
  T is a dense (p \times q) matrix
  A is a `MATAIJ`  (n \times n) matrix
  B is a `MATAIJ`  (n \times n) matrix, or the identity if `NULL`
.ve
  The resulting matrix is (np \times nq)

  A common source of a non-identity `B` is a differential-algebraic equation integrated with an implicit Runge-Kutta
  method. In that case the first operand `A` is the Jacobian $\partial F/\partial U$ and the second operand `B` is the
  (possibly singular) mass matrix $M = \partial F/\partial \dot{U}$; a `NULL` `B` recovers the identity mass matrix of an
  ODE with no algebraic constraints. See `TSIRK` and `TSSetMassMatrix()`.

  `B` must share the parallel row and column layout of `A`, and in the `MATMPIKAIJ` case it must share the nonzero
  structure of `A` (the same off-diagonal ghost columns), for example by assembling both from the same `DM`. In that
  case both operands must be assembled before the `MATKAIJ` matrix is created.

  This function increases the reference count on both `MATAIJ` matrices, so the user is free to destroy them if they are not needed.

  When `B` is not the identity, `MatMult()`, `MatMultAdd()`, `MatGetDiagonalBlock()`, and `MatInvertBlockDiagonal()`
  (hence `PCPBJACOBI`) are supported; the remaining operations raise an error in that case. These are `MatSOR()`,
  `MatGetRow()`, `MatConvert()`, and the operations built on `MatConvert()`\: `MatCreateSubMatrix()` and `MatView()` in
  any format other than `PETSC_VIEWER_ASCII_INFO`, `PETSC_VIEWER_ASCII_INFO_DETAIL`, or `PETSC_VIEWER_ASCII_IMPL`. In
  particular `-mat_view` and `-ksp_view_mat` will error on such a matrix.

.seealso: [](ch_matrices), `Mat`, `MatCreateKAIJ()`, `MatKAIJSetA()`, `MatKAIJSetB()`, `MatKAIJSetS()`, `MatKAIJSetT()`, `MATKAIJ`
@*/
PetscErrorCode MatCreateKAIJAB(Mat A, Mat B, PetscInt p, PetscInt q, const PetscScalar S[], const PetscScalar T[], Mat *kaij)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(A, MAT_CLASSID, 1);
  if (B != NULL) PetscValidHeaderSpecific(B, MAT_CLASSID, 2);
  PetscAssertPointer(kaij, 7);
  PetscCall(MatCreate(PetscObjectComm((PetscObject)A), kaij));
  PetscCall(MatSetType(*kaij, MATKAIJ));
  PetscCall(MatKAIJSetA(*kaij, A));
  PetscCall(MatKAIJSetB(*kaij, B));
  PetscCall(MatKAIJSetS(*kaij, p, q, S));
  PetscCall(MatKAIJSetT(*kaij, p, q, T));
  PetscCall(MatSetUp(*kaij));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  MATKAIJ - MATKAIJ = "kaij" - A matrix type to be used to evaluate matrices of form
    [B \otimes S + A \otimes T],
  where
.vb
    S is a dense (p \times q) matrix,
    T is a dense (p \times q) matrix,
    A is an AIJ  (n \times n) matrix,
    and B is an AIJ (n \times n) matrix, or the identity matrix.
.ve
  The resulting matrix is (np \times nq).

  S and T are always stored independently on all processes as `PetscScalar` arrays in column-major format.

  Level: advanced

  Notes:
  A linear system with multiple right-hand sides, AX = B, can be expressed in the KAIJ-friendly form of (A \otimes I) x = b,
  where x and b are column vectors containing the row-major representations of X and B.

  `MatCreateKAIJ()` leaves the second operand as the identity, giving the common (I \otimes S + A \otimes T) form; a general
  `B` is set with `MatCreateKAIJAB()` or `MatKAIJSetB()`, which supports fewer operations (see `MatCreateKAIJAB()`).

  A general `B` lets a `MATKAIJ` matrix carry a mass matrix, which is how `TSIRK` assembles the stage system of a
  differential-algebraic equation; see `MatCreateKAIJAB()` and `TSSetMassMatrix()`.

.seealso: [](ch_matrices), `Mat`, `MatKAIJSetA()`, `MatKAIJSetB()`, `MatKAIJSetS()`, `MatKAIJSetT()`, `MatKAIJGetA()`, `MatKAIJGetB()`, `MatKAIJGetS()`, `MatKAIJGetT()`, `MatCreateKAIJ()`, `MatCreateKAIJAB()`
M*/

PETSC_EXTERN PetscErrorCode MatCreate_KAIJ(Mat A)
{
  Mat_MPIKAIJ *b;
  PetscMPIInt  size;

  PetscFunctionBegin;
  PetscCall(PetscNew(&b));
  A->data = (void *)b;

  PetscCall(PetscMemzero(A->ops, sizeof(struct _MatOps)));

  b->w = NULL;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
  if (size == 1) {
    PetscCall(PetscObjectChangeTypeName((PetscObject)A, MATSEQKAIJ));
    A->ops->destroy             = MatDestroy_SeqKAIJ;
    A->ops->mult                = MatMult_SeqKAIJ;
    A->ops->multadd             = MatMultAdd_SeqKAIJ;
    A->ops->invertblockdiagonal = MatInvertBlockDiagonal_SeqKAIJ;
    A->ops->getrow              = MatGetRow_SeqKAIJ;
    A->ops->restorerow          = MatRestoreRow_SeqKAIJ;
    A->ops->sor                 = MatSOR_SeqKAIJ;
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatConvert_seqkaij_seqaij_C", MatConvert_KAIJ_AIJ));
  } else {
    PetscCall(PetscObjectChangeTypeName((PetscObject)A, MATMPIKAIJ));
    A->ops->destroy             = MatDestroy_MPIKAIJ;
    A->ops->mult                = MatMult_MPIKAIJ;
    A->ops->multadd             = MatMultAdd_MPIKAIJ;
    A->ops->invertblockdiagonal = MatInvertBlockDiagonal_MPIKAIJ;
    A->ops->getrow              = MatGetRow_MPIKAIJ;
    A->ops->restorerow          = MatRestoreRow_MPIKAIJ;
    A->ops->getdiagonalblock    = MatGetDiagonalBlock_MPIKAIJ;
    PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatConvert_mpikaij_mpiaij_C", MatConvert_KAIJ_AIJ));
  }
  A->ops->setup           = MatSetUp_KAIJ;
  A->ops->view            = MatView_KAIJ;
  A->ops->assemblyend     = MatAssemblyEnd_KAIJ;
  A->ops->createsubmatrix = MatCreateSubMatrix_KAIJ;
  PetscFunctionReturn(PETSC_SUCCESS);
}
