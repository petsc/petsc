static char help[] = "Tests the error generated when destroying an object registered with PetscObjectRegisterDestroy(), here PETSC_VIEWER_STDOUT_SELF.\n";

#include <petscsys.h>

int main(int argc, char **argv)
{
  PetscViewer viewer;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  viewer = PETSC_VIEWER_STDOUT_SELF;
  PetscCall(PetscViewerDestroy(&viewer));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   test:
     requires: !defined(PETSCTEST_VALGRIND) !defined(PETSC_HAVE_SANITIZER)
     args: -petsc_ci_portable_error_output -error_output_stdout
     filter: grep -E -v "(memory block|leaked context|not freed before MPI_Finalize|Could be the program crashed|PETSc Option Table entries|source: environment)"

TEST*/
