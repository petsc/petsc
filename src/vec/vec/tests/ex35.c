static char help[] = "Test VecGetArray4d()\n";

#include <petscvec.h>

int main(int argc, char **argv)
{
  PetscInt        cnt, m = 2, n = 3, p = 4, q = 5;
  Vec             x;
  PetscScalar ****xx;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(VecCreateSeq(PETSC_COMM_WORLD, m * n * p * q, &x));
  PetscCall(VecGetArray4d(x, m, n, p, q, 0, 0, 0, 0, &xx));
  cnt = 0;
  for (PetscInt i = 0; i < m; i++)
    for (PetscInt j = 0; j < n; j++)
      for (PetscInt k = 0; k < p; k++)
        for (PetscInt l = 0; l < q; l++) xx[i][j][k][l] = cnt++;

  PetscCall(VecRestoreArray4d(x, m, n, p, q, 0, 0, 0, 0, &xx));
  PetscCall(VecView(x, PETSC_VIEWER_STDOUT_WORLD));
  PetscCall(VecDestroy(&x));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   test:

TEST*/
