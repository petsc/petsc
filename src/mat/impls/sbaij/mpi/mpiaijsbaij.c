#include <../src/mat/impls/sbaij/mpi/mpisbaij.h> /*I "petscmat.h" I*/
#include <../src/mat/impls/aij/mpi/mpiaij.h>
#include <petsc/private/matimpl.h>
#include <petscmat.h>

PETSC_INTERN PetscErrorCode MatConvert_SeqAIJ_SeqBAIJ_Preallocate(Mat, PetscInt **);
PETSC_INTERN PetscErrorCode MatConvert_SeqAIJ_SeqSBAIJ_Preallocate(Mat, PetscInt **);

/* The code is virtually identical to MatConvert_MPIAIJ_MPIBAIJ() */
PETSC_INTERN PetscErrorCode MatConvert_MPIAIJ_MPISBAIJ(Mat A, MatType newtype, MatReuse reuse, Mat *newmat)
{
  Mat         M;
  Mat_MPIAIJ *mpimat = (Mat_MPIAIJ *)A->data;
  PetscInt   *d_nnz, *o_nnz;
  PetscInt    m, n, lm, ln, bs = A->rmap->bs;
  PetscBool   nooffprocentries;

  PetscFunctionBegin;
  if (reuse != MAT_REUSE_MATRIX) {
    const PetscBool3 symmetric = A->symmetric, hermitian = A->hermitian, spd = A->spd;

    PetscCall(MatDisAssemble_MPIAIJ(A, PETSC_FALSE));
    PetscCall(MatGetSize(A, &m, &n));
    PetscCall(MatGetLocalSize(A, &lm, &ln));
    PetscCall(MatConvert_SeqAIJ_SeqSBAIJ_Preallocate(mpimat->A, &d_nnz));
    PetscCall(MatConvert_SeqAIJ_SeqBAIJ_Preallocate(mpimat->B, &o_nnz));
    PetscCall(MatCreate(PetscObjectComm((PetscObject)A), &M));
    PetscCall(MatSetSizes(M, lm, ln, m, n));
    PetscCall(MatSetType(M, MATMPISBAIJ));
    PetscCall(MatSeqSBAIJSetPreallocation(M, bs, 0, d_nnz));
    PetscCall(MatMPISBAIJSetPreallocation(M, bs, 0, d_nnz, 0, o_nnz));
    PetscCall(PetscFree(d_nnz));
    PetscCall(PetscFree(o_nnz));
    nooffprocentries    = A->nooffprocentries;
    A->nooffprocentries = PETSC_TRUE;
    PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
    A->nooffprocentries = nooffprocentries;
    if (symmetric != PETSC_BOOL3_UNKNOWN) PetscCall(MatSetOption(A, MAT_SYMMETRIC, PetscBool3ToBool(symmetric)));
    if (hermitian != PETSC_BOOL3_UNKNOWN) PetscCall(MatSetOption(A, MAT_HERMITIAN, PetscBool3ToBool(hermitian)));
    if (spd != PETSC_BOOL3_UNKNOWN) PetscCall(MatSetOption(A, MAT_SPD, PetscBool3ToBool(spd)));
  } else M = *newmat;
  nooffprocentries    = M->nooffprocentries;
  M->nooffprocentries = PETSC_TRUE;
  /* reuse may not be equal to MAT_REUSE_MATRIX, but the basic converter will reallocate or replace newmat if this value is not used */
  /* if reuse is equal to MAT_INITIAL_MATRIX, it has been appropriately preallocated before                                          */
  /*                      MAT_INPLACE_MATRIX, it will be replaced with MatHeaderReplace below                                        */
  PetscCall(MatConvert_Basic(A, newtype, MAT_REUSE_MATRIX, &M));
  M->nooffprocentries = nooffprocentries;
  if (reuse == MAT_INPLACE_MATRIX) PetscCall(MatHeaderReplace(A, &M));
  else *newmat = M;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* contributed by Dahai Guo <dhguo@ncsa.uiuc.edu> April 2011 */
PETSC_INTERN PetscErrorCode MatConvert_MPIBAIJ_MPISBAIJ(Mat A, MatType newtype, MatReuse reuse, Mat *newmat)
{
  Mat          M;
  Mat_MPIBAIJ *mpimat = (Mat_MPIBAIJ *)A->data;
  Mat_SeqBAIJ *Aa = (Mat_SeqBAIJ *)mpimat->A->data, *Ba = (Mat_SeqBAIJ *)mpimat->B->data;
  PetscInt     maxcols = 0, bs = A->rmap->bs;
  PetscInt    *d_nnz, *o_nnz, *cols;
  PetscBool    roworiented, nooffprocentries;

  PetscFunctionBegin;
  PetscCall(PetscMalloc2(mpimat->mbs, &d_nnz, mpimat->mbs, &o_nnz));
  for (PetscInt i = 0; i < mpimat->mbs; i++) {
    const PetscInt row = mpimat->rstartbs + i;
    PetscInt       d = Aa->i[i], o = Ba->i[i];

    while (d < Aa->i[i + 1] && mpimat->cstartbs + Aa->j[d] < row) d++;
    while (o < Ba->i[i + 1] && mpimat->garray[Ba->j[o]] < row) o++;
    d_nnz[i] = Aa->i[i + 1] - d;
    o_nnz[i] = Ba->i[i + 1] - o;
    maxcols  = PetscMax(maxcols, PetscMax(d_nnz[i], o_nnz[i]));
  }
  if (reuse != MAT_REUSE_MATRIX) {
    PetscCall(MatCreate(PetscObjectComm((PetscObject)A), &M));
    PetscCall(MatSetSizes(M, A->rmap->n, A->cmap->n, A->rmap->N, A->cmap->N));
    PetscCall(MatSetType(M, MATMPISBAIJ));
    PetscCall(MatMPISBAIJSetPreallocation(M, bs, 0, d_nnz, 0, o_nnz));
  } else M = *newmat;

  roworiented = ((Mat_MPISBAIJ *)M->data)->roworiented;
  PetscCall(MatSetOption(M, MAT_ROW_ORIENTED, PETSC_FALSE));
  PetscCall(PetscMalloc1(maxcols, &cols));
  for (PetscInt i = 0; i < mpimat->mbs; i++) {
    const PetscInt row = mpimat->rstartbs + i, d = Aa->i[i + 1] - d_nnz[i], o = Ba->i[i + 1] - o_nnz[i];

    if (d_nnz[i] > 0) {
      for (PetscInt j = 0; j < d_nnz[i]; j++) cols[j] = mpimat->cstartbs + Aa->j[d + j];
      PetscCall(MatSetValuesBlocked(M, 1, &row, d_nnz[i], cols, Aa->a + d * mpimat->bs2, INSERT_VALUES));
    }
    if (o_nnz[i] > 0) {
      for (PetscInt j = 0; j < o_nnz[i]; j++) cols[j] = mpimat->garray[Ba->j[o + j]];
      PetscCall(MatSetValuesBlocked(M, 1, &row, o_nnz[i], cols, Ba->a + o * mpimat->bs2, INSERT_VALUES));
    }
  }
  PetscCall(PetscFree(cols));
  PetscCall(PetscFree2(d_nnz, o_nnz));
  PetscCall(MatSetOption(M, MAT_ROW_ORIENTED, roworiented));
  nooffprocentries    = M->nooffprocentries;
  M->nooffprocentries = PETSC_TRUE;
  PetscCall(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY));
  M->nooffprocentries = nooffprocentries;

  if (reuse == MAT_INPLACE_MATRIX) PetscCall(MatHeaderReplace(A, &M));
  else *newmat = M;
  PetscFunctionReturn(PETSC_SUCCESS);
}
