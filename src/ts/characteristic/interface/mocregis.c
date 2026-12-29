#include <petsc/private/characteristicimpl.h> /*I "petsccharacteristic.h" I*/

PETSC_EXTERN PetscErrorCode CharacteristicCreate_DA(Characteristic);

/*@
  CharacteristicRegisterAll - Registers all of the methods in the `Characteristic` package.

  Not Collective

  Level: advanced

.seealso: [](ch_ts), `CharacteristicRegisterDestroy()`
@*/
PetscErrorCode CharacteristicRegisterAll(void)
{
  PetscFunctionBegin;
  if (CharacteristicRegisterAllCalled == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  CharacteristicRegisterAllCalled = PETSC_TRUE;

  PetscCall(CharacteristicRegister(CHARACTERISTICDA, CharacteristicCreate_DA));
  PetscFunctionReturn(PETSC_SUCCESS);
}
