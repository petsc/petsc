static char help[] = "Illustrate how to do one symbolic factorization and multiple numeric factorizations using same matrix nonzero structure. \n\n";

#include <petscmat.h>

int main(int argc, char **args)
{
  PetscInt       rstart, rend, N = 10, num_numfac = 5, col[3], relaxation = 0;
  Mat            A[5], F;
  Vec            u, x, b;
  PetscMPIInt    rank;
  PetscScalar    value[3];
  PetscReal      norm, tol = 100 * PETSC_MACHINE_EPSILON;
  IS             perm = NULL, iperm = NULL;
  MatFactorInfo  info;
  MatFactorError error;
  MatFactorType  facttype = MAT_FACTOR_LU;
  PetscBool      recovery = PETSC_FALSE, workspace = PETSC_FALSE, canuseordering;
  char           solvertype[64], factortype[64];

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &N, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-test_recovery", &recovery, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-mumps_workspace_relaxation", &relaxation, &workspace));
  if (recovery == PETSC_TRUE) tol = PETSC_SQRT_MACHINE_EPSILON;
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-tol", &tol, NULL));

  /* Create and assemble matrices, all have same data structure */
  for (PetscInt k = 0; k < num_numfac; k++) {
    PetscCall(MatCreate(PETSC_COMM_WORLD, &A[k]));
    PetscCall(MatSetSizes(A[k], PETSC_DECIDE, PETSC_DECIDE, N, N));
    PetscCall(MatSetFromOptions(A[k]));
    PetscCall(MatSetUp(A[k]));
    PetscCall(MatGetOwnershipRange(A[k], &rstart, &rend));

    value[0] = -1.0 * (k + 1);
    value[1] = 2.0 * (k + 1);
    value[2] = -1.0 * (k + 1);
    for (PetscInt i = rstart; i < rend; i++) {
      if (recovery == PETSC_TRUE)
        for (PetscInt j = 0; j < N; ++j) PetscCall(MatSetValue(A[k], i, j, 1.0, INSERT_VALUES));
      else {
        col[0] = i - 1;
        col[1] = i;
        col[2] = i + 1;
        if (i == 0) PetscCall(MatSetValues(A[k], 1, &i, 2, col + 1, value + 1, INSERT_VALUES));
        else if (i == N - 1) PetscCall(MatSetValues(A[k], 1, &i, 2, col, value, INSERT_VALUES));
        else PetscCall(MatSetValues(A[k], 1, &i, 3, col, value, INSERT_VALUES));
      }
    }
    PetscCall(MatAssemblyBegin(A[k], MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(A[k], MAT_FINAL_ASSEMBLY));
    PetscCall(MatSetOption(A[k], MAT_NEW_NONZERO_LOCATION_ERR, PETSC_TRUE));
    if (recovery == PETSC_TRUE && (k > 0 || workspace == PETSC_TRUE)) PetscCall(MatShift(A[k], k + 1.0));
  }

  /* Create vectors */
  PetscCall(MatCreateVecs(A[0], &x, &b));
  PetscCall(VecDuplicate(x, &u));

  /* Set rhs vector b */
  PetscCall(VecSet(b, 1.0));

  /* Get a symbolic factor F from A[0] */
  PetscCall(PetscStrncpy(solvertype, "petsc", sizeof(solvertype)));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-mat_solver_type", solvertype, sizeof(solvertype), NULL));
  PetscCall(PetscOptionsGetEnum(NULL, NULL, "-mat_factor_type", MatFactorTypes, (PetscEnum *)&facttype, NULL));

  if (recovery == PETSC_TRUE) PetscCall(MatSetErrorIfFailure(A[0], PETSC_FALSE));
  PetscCall(MatGetFactor(A[0], solvertype, facttype, &F));
  PetscCall(MatFactorGetCanUseOrdering(F, &canuseordering));
  if (workspace == PETSC_TRUE) PetscCall(MatMumpsSetIcntl(F, 14, relaxation));
  PetscCall(PetscStrncpy(factortype, MatFactorTypes[facttype], sizeof(factortype)));
  PetscCall(PetscStrtoupper(solvertype));
  PetscCall(PetscStrtoupper(factortype));
  if (recovery == PETSC_FALSE) PetscCall(PetscPrintf(PETSC_COMM_WORLD, " %s %s:\n", solvertype, factortype));

  PetscCall(MatFactorInfoInitialize(&info));
  info.fill = 5.0;
  if (canuseordering == PETSC_TRUE) PetscCall(MatGetOrdering(A[0], MATORDERINGNATURAL, &perm, &iperm));
  switch (facttype) {
  case MAT_FACTOR_LU:
    PetscCall(MatLUFactorSymbolic(F, A[0], perm, iperm, &info));
    break;
  case MAT_FACTOR_ILU:
    PetscCall(MatILUFactorSymbolic(F, A[0], perm, iperm, &info));
    break;
  case MAT_FACTOR_ICC:
    PetscCall(MatICCFactorSymbolic(F, A[0], perm, &info));
    break;
  case MAT_FACTOR_CHOLESKY:
    PetscCall(MatCholeskyFactorSymbolic(F, A[0], perm, &info));
    break;
  default:
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_SUP, "Not for factor type %s", factortype);
  }

  if (recovery == PETSC_TRUE) {
    if (facttype == MAT_FACTOR_CHOLESKY) PetscCall(MatCholeskyFactorNumeric(F, A[0], &info));
    else PetscCall(MatLUFactorNumeric(F, A[0], &info));
    // Workspace recovery changes only ICNTL(14) and reuses the matrix and symbolic factorization.
    if (workspace == PETSC_TRUE) PetscCall(MatMumpsSetIcntl(F, 14, 100));
    else PetscCall(MatShift(A[0], 1.0));
  }

  /* Compute numeric factors using same F, then solve */
  for (PetscInt k = 0; k < num_numfac; k++) {
    switch (facttype) {
    case MAT_FACTOR_LU:
    case MAT_FACTOR_ILU:
      PetscCall(MatLUFactorNumeric(F, A[k], &info));
      break;
    case MAT_FACTOR_ICC:
    case MAT_FACTOR_CHOLESKY:
      PetscCall(MatCholeskyFactorNumeric(F, A[k], &info));
      break;
    default:
      SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_SUP, "Not for factor type %s", factortype);
    }
    if (recovery == PETSC_TRUE) {
      PetscCall(MatFactorGetError(F, &error));
      PetscCheck(error == MAT_FACTOR_NOERROR, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Numeric factorization did not recover");
    }

    /* Solve A[k] * x = b */
    PetscCall(MatSolve(F, b, x));

    /* Check the residual */
    PetscCall(MatMult(A[k], x, u));
    PetscCall(VecAXPY(u, -1.0, b));
    PetscCall(VecNorm(u, NORM_INFINITY, &norm));
    PetscCheck(recovery == PETSC_FALSE || norm <= tol, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect solution after factorization reuse: residual %g", (double)norm);
    if (norm > tol) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%" PetscInt_FMT "-the %s numfact and solve: residual %g\n", k, factortype, (double)norm));
  }

  /* Free data structures */
  for (PetscInt k = 0; k < num_numfac; k++) PetscCall(MatDestroy(&A[k]));
  PetscCall(MatDestroy(&F));
  PetscCall(ISDestroy(&perm));
  PetscCall(ISDestroy(&iperm));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&u));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   test:

   test:
      suffix: 2
      args: -mat_solver_type superlu
      requires: superlu

   testset:
      nsize: 2
      requires: mumps
      args: -mat_solver_type mumps
      output_file: output/ex28_3.out

      test:
        suffix: 3
        requires: !__float128
      test:
        suffix: 3___float128
        requires: __float128
        args: -tol 1e-14

   test:
      suffix: 4
      args: -mat_solver_type cusparse -mat_type aijcusparse -mat_factor_type {{lu cholesky ilu icc}separate output}
      requires: cuda

   test:
      suffix: hip_icc
      args: -mat_solver_type hipsparse -mat_type aijhipsparse -mat_factor_type icc
      requires: hip
      filter: sed s/HIPSPARSE/CUSPARSE/
      output_file: output/ex28_4_mat_factor_type-icc.out

   testset:
      requires: mumps
      args: -mat_solver_type mumps -mat_factor_type {{lu cholesky}} -test_recovery
      nsize: {{1 2}}
      output_file: output/empty.out

      test:
        suffix: mumps_recovery
        requires: !__float128
        args: -n 2

      test:
        suffix: mumps_recovery___float128
        requires: __float128
        args: -n 2 -tol 1e-14

      test:
        suffix: mumps_empty
        args: -n 0

      test:
        suffix: mumps_workspace
        requires: !__float128
        args: -n 100 -mumps_workspace_relaxation -95

      test:
        suffix: mumps_workspace___float128
        requires: __float128
        args: -n 100 -mumps_workspace_relaxation -95 -tol 1e-14

TEST*/
