static const char help[] = "Tests successful factorization recovery and reuse. Use -tol to set the relative residual tolerance.\n";

#include <petscpc.h>

int main(int argc, char **argv)
{
  Mat            A, F;
  PC             pc;
  Vec            x, b, r;
  PetscInt       n = 2, start, end, memory = 0, relaxation = 0;
  PetscReal      norm, bnorm, tol = PETSC_SQRT_MACHINE_EPSILON;
  PetscBool      workspace = PETSC_FALSE, symbolic = PETSC_FALSE, same;
  PetscObjectId  factorid;
  PCFailedReason reason;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-tol", &tol, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-mumps_memory_limit", &memory, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-mumps_workspace_relaxation", &relaxation, &workspace));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-mumps_symbolic_recovery", &symbolic, NULL));
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, n, n));
  PetscCall(MatSetType(A, MATAIJ));
  PetscCall(MatSetUp(A));
  PetscCall(MatGetOwnershipRange(A, &start, &end));
  for (PetscInt i = start; i < end; ++i)
    for (PetscInt j = 0; j < n; ++j) PetscCall(MatSetValue(A, i, j, 1.0, INSERT_VALUES));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  if (workspace == PETSC_TRUE) PetscCall(MatShift(A, 1.0));
  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecDuplicate(b, &r));
  PetscCall(PCCreate(PETSC_COMM_WORLD, &pc));
  PetscCall(PCSetType(pc, PCLU));
  PetscCall(PCSetOperators(pc, A, A));
  PetscCall(PCSetFromOptions(pc));
  PetscCall(PCSetErrorIfFailure(pc, PETSC_FALSE));
  PetscCall(PCFactorSetUpMatSolverType(pc));
  PetscCall(PCFactorGetMatrix(pc, &F));
  if (memory) PetscCall(MatMumpsSetIcntl(F, 23, memory));
  if (workspace == PETSC_TRUE) PetscCall(MatMumpsSetIcntl(F, 14, relaxation));
  // User ordering without PERM_IN makes the initial MUMPS analysis fail.
  if (symbolic == PETSC_TRUE) PetscCall(MatMumpsSetIcntl(F, 7, 1));
  PetscCall(PCSetUp(pc));
  PetscCall(PetscObjectGetId((PetscObject)F, &factorid));
  if (memory) PetscCall(MatMumpsSetIcntl(F, 23, 0));
  if (workspace == PETSC_TRUE) PetscCall(MatMumpsSetIcntl(F, 14, 100));
  if (symbolic == PETSC_TRUE) PetscCall(MatMumpsSetIcntl(F, 7, 7));

  for (PetscInt i = 0; i < 3; ++i) {
    const PetscBool reuse = (PetscBool)(i == 1 || (i == 0 && symbolic == PETSC_FALSE));

    if (i == 2) {
      PetscCall(PCReset(pc));
      PetscCall(PCSetOperators(pc, A, A));
    }
    PetscCall(MatShift(A, 1.0));
    PetscCall(VecSet(x, 1.0));
    PetscCall(MatMult(A, x, b));
    PetscCall(PCSetUp(pc));
    PetscCall(PCGetFailedReason(pc, &reason));
    PetscCheck(reason == PC_NOERROR, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Factorization did not recover");
    PetscCall(PCFactorGetMatrix(pc, &F));
    PetscCall(PetscObjectCompareId((PetscObject)F, factorid, &same));
    PetscCheck(same == reuse, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the factorization object to be %s", reuse == PETSC_TRUE ? "reused" : "rebuilt");
    PetscCall(PetscObjectGetId((PetscObject)F, &factorid));
    PetscCall(PCApply(pc, b, x));
    PetscCall(MatMult(A, x, r));
    PetscCall(VecAXPY(r, -1.0, b));
    PetscCall(VecNorm(r, NORM_2, &norm));
    PetscCall(VecNorm(b, NORM_2, &bnorm));
    PetscCheck(norm <= tol * bnorm, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect solution after factorization reuse: relative residual %g", (double)(norm / bnorm));
  }
  PetscCall(PCDestroy(&pc));
  PetscCall(VecDestroy(&r));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&x));
  PetscCall(MatDestroy(&A));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: petsc
    args: -n 1 -pc_type {{lu cholesky}} -pc_factor_zeropivot 1.5
    output_file: output/empty.out

  testset:
    requires: mumps !__float128
    args: -pc_type {{lu cholesky}} -pc_factor_mat_solver_type mumps
    nsize: {{1 2}}
    output_file: output/empty.out

    test:
      suffix: mumps_zeropivot

    test:
      suffix: mumps_memory
      args: -n 1000 -mumps_memory_limit 1
      nsize: 2

    test:
      suffix: mumps_workspace
      args: -n 100 -mumps_workspace_relaxation -95

    test:
      suffix: mumps_symbolic
      args: -mumps_symbolic_recovery

  testset:
    requires: mumps __float128
    # MUMPS uses double precision by default in a quadruple-precision PETSc build.
    args: -pc_type {{lu cholesky}} -pc_factor_mat_solver_type mumps -tol 1e-14
    nsize: {{1 2}}
    output_file: output/empty.out

    test:
      suffix: mumps_zeropivot___float128

    test:
      suffix: mumps_memory___float128
      args: -n 1000 -mumps_memory_limit 1
      nsize: 2

    test:
      suffix: mumps_workspace___float128
      args: -n 100 -mumps_workspace_relaxation -95

    test:
      suffix: mumps_symbolic___float128
      args: -mumps_symbolic_recovery

TEST*/
