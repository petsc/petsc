static const char help[] = "Test recovery from a zero pivot and block growth.\n";

#include <petscksp.h>

int main(int argc, char **argv)
{
  Mat                A;
  KSP                ksp;
  Vec                x, b;
  KSPConvergedReason reason;
  PetscInt           start, end, bs = 1, blocks[2];
  PetscReal          norm;
  PetscScalar        offdiag = 1.0;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-bs", &bs, NULL));
  blocks[0] = bs;
  blocks[1] = 3 - bs;
  PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, 3, 3, PETSC_DECIDE, PETSC_DECIDE, 2, NULL, 0, NULL, &A));
  PetscCall(MatSetVariableBlockSizes(A, 2, blocks));
  PetscCall(MatGetOwnershipRange(A, &start, &end));
  for (PetscInt i = start; i < end; i++) PetscCall(MatSetValue(A, i, i, i == bs - 1 ? 0.0 : 1.0, INSERT_VALUES));
#if PetscDefined(USE_COMPLEX)
  offdiag += PETSC_i;
#endif
  PetscCall(MatSetValue(A, start, start + 1, offdiag, INSERT_VALUES));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecSet(b, 1.0));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCheck(reason == KSP_DIVERGED_PC_FAILED, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Zero pivot gave %s", KSPConvergedReasons[reason]);

  if (!start) PetscCall(MatSetValue(A, bs - 1, bs - 1, 1.0, INSERT_VALUES));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCheck(reason > 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Repaired matrix gave %s", KSPConvergedReasons[reason]);

  // Increase the inverse storage from five entries to nine without an assembly or a reset
  blocks[0] = 0;
  blocks[1] = 3;
  PetscCall(MatSetVariableBlockSizes(A, 2, blocks));
  PetscCall(MatSetOption(A, MAT_ROW_ORIENTED, PETSC_FALSE));
  PetscCall(KSPSetType(ksp, KSPPREONLY));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(MatMult(A, x, b));
  PetscCall(VecShift(b, -1.0));
  PetscCall(VecNorm(b, NORM_INFINITY, &norm));
  PetscCheck(norm < PETSC_SMALL, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Residual after block growth %g", (double)norm);

  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(MatDestroy(&A));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    nsize: {{1 3}}
    args: -pc_type vpbjacobi -bs {{1 2}}
    output_file: output/empty.out

TEST*/
