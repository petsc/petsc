static char help[] = "Tests MatPermute() in parallel.\n\n";
/* Results:
   Sequential:
   - seqaij:   correct permutation
   - seqbaij:  permutation not supported for this MATTYPE
   - seqsbaij: permutation not supported for this MATTYPE
   Parallel:
   - mpiaij:   correct permutation
   - mpibaij:  correct permutation
   - mpisbaij: correct permutation
 */

#include <petscmat.h>

/* Compare MatPermute() of a symmetric MATSBAIJ matrix with MatPermute() of its MATAIJ copy, for equal and for different row and column permutations */
static PetscErrorCode TestSBAIJ(void)
{
  const PetscInt perm[2][8] = {
    {5, 3, 6, 1, 7, 2, 0, 4},
    {2, 7, 0, 4, 6, 1, 5, 3}
  };
  Mat       A, Aaij, B, Baij;
  IS        is[2];
  PetscInt  rstart, rend;
  PetscBool equal;

  PetscFunctionBeginUser;
  PetscCall(MatCreateSBAIJ(PETSC_COMM_WORLD, 1, PETSC_DECIDE, PETSC_DECIDE, 8, 8, 3, NULL, 2, NULL, &A));
  PetscCall(MatGetOwnershipRange(A, &rstart, &rend));
  for (PetscInt i = rstart; i < rend; i++) {
    PetscCall(MatSetValue(A, i, i, 4.0 + i, INSERT_VALUES));
    if (i + 1 < 8) PetscCall(MatSetValue(A, i, i + 1, -1.0 - i, INSERT_VALUES));
    if (i + 3 < 8) PetscCall(MatSetValue(A, i, i + 3, 0.5 + i, INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatConvert(A, MATAIJ, MAT_INITIAL_MATRIX, &Aaij));
  for (PetscInt k = 0; k < 2; k++) {
    PetscCall(ISCreateGeneral(PETSC_COMM_WORLD, rend - rstart, perm[k] + rstart, PETSC_USE_POINTER, is + k));
    PetscCall(ISSetPermutation(is[k]));
  }
  for (PetscInt k = 0; k < 2; k++) {
    PetscCall(MatPermute(A, is[0], is[k], &B));
    PetscCall(MatPermute(Aaij, is[0], is[k], &Baij));
    PetscCall(MatMultEqual(B, Baij, 3, &equal));
    PetscCheck(equal == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "MatPermute() of MATSBAIJ and MATAIJ differ");
    PetscCall(MatDestroy(&B));
    PetscCall(MatDestroy(&Baij));
  }
  for (PetscInt k = 0; k < 2; k++) PetscCall(ISDestroy(is + k));
  PetscCall(MatDestroy(&Aaij));
  PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  const struct {
    PetscInt    i, j;
    PetscScalar v;
  } entries[] = {
    {0, 3, 1.},
    {1, 2, 2.},
    {2, 1, 3.},
    {2, 5, 4.},
    {3, 0, 5.},
    {3, 6, 6.},
    {4, 1, 7.},
    {4, 4, 8.}
  };
  const PetscInt ixrow[5] = {4, 2, 1, 0, 3}, ixcol[7] = {5, 3, 6, 1, 2, 0, 4};
  Mat            A, B;
  PetscInt       rstart, rend, cstart, cend;
  IS             isrow, iscol;
  PetscViewer    viewer;
  PetscBool      view_sparse, test_sbaij = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  /* ------- Assemble matrix, --------- */
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, 5, 7));
  PetscCall(MatSetFromOptions(A));
  PetscCall(MatSetUp(A));
  PetscCall(MatGetOwnershipRange(A, &rstart, &rend));
  PetscCall(MatGetOwnershipRangeColumn(A, &cstart, &cend));

  for (PetscInt i = 0; i < (PetscInt)PETSC_STATIC_ARRAY_LENGTH(entries); i++) PetscCall(MatSetValue(A, entries[i].i, entries[i].j, entries[i].v, INSERT_VALUES));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

  /* ------ Prepare index sets ------ */
  PetscCall(ISCreateGeneral(PETSC_COMM_WORLD, rend - rstart, ixrow + rstart, PETSC_USE_POINTER, &isrow));
  PetscCall(ISCreateGeneral(PETSC_COMM_WORLD, cend - cstart, ixcol + cstart, PETSC_USE_POINTER, &iscol));
  PetscCall(ISSetPermutation(isrow));
  PetscCall(ISSetPermutation(iscol));

  PetscCall(PetscViewerASCIIGetStdout(PETSC_COMM_WORLD, &viewer));
  view_sparse = PETSC_FALSE;
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-view_sparse", &view_sparse, NULL));
  if (view_sparse == PETSC_FALSE) PetscCall(PetscViewerPushFormat(viewer, PETSC_VIEWER_ASCII_DENSE));
  PetscCall(PetscViewerASCIIPrintf(viewer, "Original matrix\n"));
  PetscCall(MatView(A, viewer));

  PetscCall(MatPermute(A, isrow, iscol, &B));
  PetscCall(PetscViewerASCIIPrintf(viewer, "Permuted matrix\n"));
  PetscCall(MatView(B, viewer));

  if (view_sparse == PETSC_FALSE) PetscCall(PetscViewerPopFormat(viewer));
  PetscCall(PetscViewerASCIIPrintf(viewer, "Row permutation\n"));
  PetscCall(ISView(isrow, viewer));
  PetscCall(PetscViewerASCIIPrintf(viewer, "Column permutation\n"));
  PetscCall(ISView(iscol, viewer));

  PetscCall(PetscOptionsGetBool(NULL, NULL, "-test_sbaij", &test_sbaij, NULL));
  if (test_sbaij == PETSC_TRUE) PetscCall(TestSBAIJ());

  /* Free data structures */
  PetscCall(ISDestroy(&isrow));
  PetscCall(ISDestroy(&iscol));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&B));

  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   build:
      requires: !complex

   test:
      args: -view_sparse

   test:
      suffix: 2
      nsize: 2
      args: -view_sparse -test_sbaij

   test:
      suffix: 2b
      nsize: 2
      args: -mat_type baij -view_sparse

   test:
      suffix: 3
      nsize: 3
      args: -view_sparse -test_sbaij

   test:
      suffix: 3b
      nsize: 3
      args: -mat_type baij -view_sparse

   test:
      suffix: dense
      args: -mat_type dense

TEST*/
