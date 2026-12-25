#include <../src/mat/impls/mffd/mffdimpl.h> /*I  "petscmat.h"   I*/

PETSC_EXTERN PetscErrorCode MatCreateMFFD_DS(MatMFFD);
PETSC_EXTERN PetscErrorCode MatCreateMFFD_WP(MatMFFD);

/*@
  MatMFFDRegisterAll - Registers the built-in methods for computing the differencing parameter `h` in `MATMFFD`.

  Not Collective

  Level: developer

.seealso: `MATMFFD`, `MatMFFDRegister()`, `MatCreateMFFD()`,
          `MatMFFDSetType()`
@*/
PetscErrorCode MatMFFDRegisterAll(void)
{
  PetscFunctionBegin;
  if (MatMFFDRegisterAllCalled == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  MatMFFDRegisterAllCalled = PETSC_TRUE;

  PetscCall(MatMFFDRegister(MATMFFD_DS, MatCreateMFFD_DS));
  PetscCall(MatMFFDRegister(MATMFFD_WP, MatCreateMFFD_WP));
  PetscFunctionReturn(PETSC_SUCCESS);
}
