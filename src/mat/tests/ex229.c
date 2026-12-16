static char help[] = "Test rectangular MATMFFD products and function vector types\n\n";

#include <petscmat.h>

static PetscErrorCode myF(PetscCtx ctx, Vec x, Vec y)
{
  const PetscScalar *ax;
  PetscScalar       *ay;
  PetscInt           i, j, m, n;

  PetscFunctionBegin;
  PetscCall(VecGetArrayRead(x, &ax));
  PetscCall(VecGetArray(y, &ay));
  PetscCall(VecGetLocalSize(y, &m));
  PetscCall(VecGetLocalSize(x, &n));
  for (i = 0; i < m; i++) {
    PetscScalar xx, yy;

    yy = 0.0;
    for (j = 0; j < n; j++) {
      xx = PetscPowScalarInt(ax[j], i + 1);
      yy += xx;
    }
    ay[i] = yy;
  }
  PetscCall(VecRestoreArray(y, &ay));
  PetscCall(VecRestoreArrayRead(x, &ax));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Identity(PetscCtx ctx, Vec x, Vec y)
{
  PetscBool ismpi;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectTypeCompare((PetscObject)y, VECMPI, &ismpi));
  PetscCheck(ismpi == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the output vector type for both function evaluations");
  PetscCall(VecCopy(x, y));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  Mat       A, B, C;
  Vec       base, f;
  PetscInt  m = 3, n = 2;
  PetscBool equal;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &m, NULL));
  PetscCall(MatCreateMFFD(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, m, n, &A));
  PetscCall(MatCreateVecs(A, &base, &f));
  {
    Mat       J;
    Vec       u, x, y, residual;
    PetscBool match;

    PetscCall(MatCreateMFFD(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, m, n, &J));
    PetscCall(VecCreateNest(PETSC_COMM_WORLD, 1, NULL, &base, &u));
    PetscCall(MatMFFDSetBase(J, u, NULL));
    PetscCall(MatCreateVecs(J, NULL, &y));
    PetscCall(PetscObjectTypeCompare((PetscObject)y, VECNEST, &match));
    PetscCheck(match == (m == n ? PETSC_TRUE : PETSC_FALSE), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Incorrect use of the base vector for the range");
    PetscCall(VecDestroy(&y));
    PetscCall(VecCreateNest(PETSC_COMM_WORLD, 1, NULL, &f, &residual));
    PetscCall(MatMFFDSetBase(J, u, residual));
    PetscCall(MatCreateVecs(J, &x, &y));
    PetscCall(VecCopy(u, x));
    PetscCall(VecCopy(residual, y));
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&y));
    // MatCreateVecs() must create a range vector after the matrix releases a nested function vector.
    PetscCall(MatMFFDSetBase(J, u, NULL));
    PetscCall(MatCreateVecs(J, NULL, &y));
    PetscCall(VecDestroy(&y));
    PetscCall(MatMFFDSetBase(J, u, f));
    PetscCall(MatCreateVecs(J, NULL, &y));
    PetscCall(PetscObjectTypeCompare((PetscObject)y, VECNEST, &match));
    PetscCheck(match == PETSC_FALSE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the new function vector as the range template");
    PetscCall(VecDestroy(&y));
    PetscCall(MatSetVecType(J, VECMPI));
    PetscCall(MatCreateVecs(J, &x, NULL));
    PetscCall(PetscObjectTypeCompare((PetscObject)x, VECNEST, &match));
    PetscCheck(match == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Expected the base vector to take precedence over the default vector type");
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&u));
    PetscCall(VecDestroy(&residual));
    PetscCall(MatDestroy(&J));
  }
  PetscCall(VecSet(base, 0.0));
  if (m == n) {
    Vec       diag;
    VecType   vtype;
    PetscBool same;

    PetscCall(VecCreateMPI(PETSC_COMM_WORLD, PETSC_DECIDE, m, &diag));
    PetscCall(MatMFFDSetFunction(A, Identity, NULL));
    PetscCall(MatMFFDSetBase(A, base, f));
    PetscCall(MatGetVecType(A, &vtype));
    PetscCall(PetscObjectTypeCompare((PetscObject)f, vtype, &same));
    PetscCheck(same == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The matrix did not inherit the supplied function vector type");
    PetscCall(MatMFFDSetBase(A, base, NULL));
    // On one rank the matrix uses VECSEQ, while the product and its work vector use VECMPI.
    PetscCall(VecSet(base, 1.0));
    PetscCall(MatMult(A, base, diag));
    PetscCall(VecSet(base, 0.0));
    PetscCall(VecSet(diag, 0.0));
    PetscCall(MatMFFDSetBase(A, base, diag));
    PetscCall(MatGetVecType(A, &vtype));
    PetscCall(PetscObjectTypeCompare((PetscObject)f, vtype, &same));
    PetscCheck(same == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The matrix vector type changed with the base");
    PetscCall(VecDestroy(&diag));
  }
  PetscCall(VecSet(base, 2.0));
  PetscCall(MatMFFDSetFunction(A, myF, NULL));
  PetscCall(MatMFFDSetBase(A, base, NULL));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatComputeOperator(A, NULL, &B));

  PetscCall(myF(NULL, base, f));
  PetscCall(MatMFFDSetBase(A, base, f));
  PetscCall(VecDestroy(&f));
  PetscCall(VecDestroy(&base));
  PetscCall(MatComputeOperator(A, NULL, &C));
  PetscCall(MatEqual(B, C, &equal));
  PetscCheck(equal == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The supplied and internally computed base function values produced different operators");

  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&B));
  PetscCall(MatDestroy(&C));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

    test:
      nsize: {{1 2 3 4}}
      output_file: output/empty.out

    test:
      suffix: vec_type
      nsize: {{1 2}}
      args: -m 3 -n 3
      output_file: output/empty.out

    test:
      suffix: mat_type
      args: -mat_type aij -options_left no
      output_file: output/empty.out

TEST*/
