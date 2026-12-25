#include <petscpf.h> /*I   "petscpf.h"   I*/
#include <../src/vec/pf/pfimpl.h>

PETSC_INTERN PetscErrorCode PFCreate_Constant(PF, void *);
PETSC_INTERN PetscErrorCode PFCreate_Quick(PF, void *);
PETSC_INTERN PetscErrorCode PFCreate_Identity(PF, void *);
#if PetscDefined(HAVE_POPEN) && PetscDefined(USE_SHARED_LIBRARIES) && PetscDefined(HAVE_DYNAMIC_LIBRARIES)
PETSC_INTERN PetscErrorCode PFCreate_String(PF, void *);
#endif
#if PetscDefined(HAVE_MATLAB)
PETSC_INTERN PetscErrorCode PFCreate_Matlab(PF, void *);
#endif

/*@
  PFRegisterAll - Registers all of the preconditioners in the PF package.

  Not Collective

  Level: advanced

.seealso: `PFRegister()`, `PFRegisterDestroy()`
@*/
PetscErrorCode PFRegisterAll(void)
{
  PetscFunctionBegin;
  if (PFRegisterAllCalled == PETSC_TRUE) PetscFunctionReturn(PETSC_SUCCESS);
  PFRegisterAllCalled = PETSC_TRUE;

  PetscCall(PFRegister(PFCONSTANT, PFCreate_Constant));
  PetscCall(PFRegister(PFQUICK, PFCreate_Quick));
  PetscCall(PFRegister(PFIDENTITY, PFCreate_Identity));
#if PetscDefined(HAVE_POPEN) && PetscDefined(USE_SHARED_LIBRARIES) && PetscDefined(HAVE_DYNAMIC_LIBRARIES)
  PetscCall(PFRegister(PFSTRING, PFCreate_String));
#endif
#if PetscDefined(HAVE_MATLAB)
  PetscCall(PFRegister(PFMATLAB, PFCreate_Matlab));
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}
