static char help[] = "Tests null-space projection when SNES replaces a nonsymmetric Jacobian with a matrix-free operator.\n\n";

#include <petscsnes.h>

static PetscErrorCode FormFunction(SNES snes, Vec x, Vec f, PetscCtx ctx)
{
  const PetscScalar *xx;
  PetscScalar       *ff;

  PetscFunctionBeginUser;
  PetscCall(VecGetArrayRead(x, &xx));
  PetscCall(VecGetArrayWrite(f, &ff));
  ff[0] = xx[1];
  ff[1] = xx[1] * xx[1] * (1 + xx[1]);
  PetscCall(VecRestoreArrayWrite(f, &ff));
  PetscCall(VecRestoreArrayRead(x, &xx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  SNES              snes;
  Mat               A, J;
  Vec               x, f, y, e1, e2;
  MatNullSpace      right, left, space;
  PetscScalar       a[]  = {0, 0, 1, 0};
  const PetscScalar v1[] = {1, 0}, v2[] = {0, 1};
  PetscReal         error;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, 2, 2, a, &A));
  PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, 2, v1, &e1));
  PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, 2, v2, &e2));
  PetscCall(MatNullSpaceCreate(PETSC_COMM_SELF, PETSC_FALSE, 1, &e1, &right));
  PetscCall(MatNullSpaceCreate(PETSC_COMM_SELF, PETSC_FALSE, 1, &e2, &left));
  PetscCall(MatSetNullSpace(A, right));
  PetscCall(MatSetTransposeNullSpace(A, left));

  PetscCall(MatCreateVecs(A, &x, &f));
  PetscCall(VecDuplicate(f, &y));
  PetscCall(VecSet(x, 0.0));
  PetscCall(SNESCreate(PETSC_COMM_SELF, &snes));
  PetscCall(SNESSetSolution(snes, x));
  PetscCall(SNESSetFunction(snes, f, FormFunction, NULL));
  PetscCall(SNESSetJacobian(snes, A, A, NULL, NULL));
  PetscCall(SNESSetUseMatrixFree(snes, PETSC_FALSE, PETSC_TRUE));
  PetscCall(SNESSetFromOptions(snes));
  PetscCall(SNESSetUp(snes));
  PetscCall(SNESGetJacobian(snes, &J, NULL, NULL, NULL));
  PetscCall(MatGetNullSpace(J, &space));
  PetscCheck(space == right, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Missing right null space on the matrix-free Jacobian");

  // The quadratic and cubic terms introduce errors along e2 in forward and centered differences, respectively.
  PetscCall(SNESComputeFunction(snes, x, f));
  PetscCall(SNESComputeJacobian(snes, x, J, J));
  PetscCall(MatMult(J, e2, y));
  PetscCall(VecAXPY(y, -1.0, e1));
  PetscCall(VecNorm(y, NORM_INFINITY, &error));
  PetscCheck(error <= 10 * PETSC_MACHINE_EPSILON, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Incorrect projected Jacobian product, error %g", (double)error);

  if (!PetscDefined(USE_COMPLEX)) {
    PetscBool mffd;

    PetscCall(PetscObjectTypeCompare((PetscObject)J, MATMFFD, &mffd));
    if (mffd == PETSC_TRUE) {
      PetscInt before, after;

      PetscCall(MatMFFDSetStencil(J, MATMFFD_STENCIL_CENTERED));
      PetscCall(SNESGetNumberFunctionEvals(snes, &before));
      PetscCall(MatMult(J, e2, y));
      PetscCall(SNESGetNumberFunctionEvals(snes, &after));
      PetscCheck(after - before == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Expected two centered function evaluations");
      PetscCall(VecAXPY(y, -1.0, e1));
      PetscCall(VecNorm(y, NORM_INFINITY, &error));
      PetscCheck(error <= 10 * PETSC_MACHINE_EPSILON, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Incorrect projected centered product, error %g", (double)error);
    }
  }

  PetscCall(SNESDestroy(&snes));
  PetscCall(MatDestroy(&A));
  PetscCall(MatNullSpaceDestroy(&right));
  PetscCall(MatNullSpaceDestroy(&left));
  PetscCall(VecDestroy(&e1));
  PetscCall(VecDestroy(&e2));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&f));
  PetscCall(VecDestroy(&y));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   testset:
     output_file: output/empty.out
     test:
       suffix: mffd
     test:
       suffix: more
       requires: double !complex
       args: -snes_mf_version 2 -snes_mf_umin 1

TEST*/
