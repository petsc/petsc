#include <petsc/private/ftnimpl.h>
#include <petscis.h>

#if PetscDefined(HAVE_FORTRAN_CAPS)
  #define islocaltoglobalmpnggetinfosize_ ISLOCALTOGLOBALMPNGGETINFOSIZE
  #define islocaltoglobalmappinggetinfo_  ISLOCALTOGLOBALMAPPINGGETINFO
#elif !PetscDefined(HAVE_FORTRAN_UNDERSCORE)
  #define islocaltoglobalmpnggetinfosize_ islocaltoglobalmpnggetinfosize
  #define islocaltoglobalmappinggetinfo_  islocaltoglobalmappinggetinfo
#endif

static PetscInt  *sprocs, *snumprocs, **sindices;
static PetscBool  called;
PETSC_EXTERN void islocaltoglobalmpnggetinfosize_(ISLocalToGlobalMapping *mapping, PetscInt *size, PetscInt *maxnumprocs, PetscErrorCode *ierr)
{
  if (called == PETSC_TRUE) {
    *ierr = PETSC_ERR_ARG_WRONGSTATE;
    return;
  }
  *ierr = ISLocalToGlobalMappingGetInfo(*mapping, size, &sprocs, &snumprocs, &sindices);
  if (*ierr) return;
  *maxnumprocs = 0;
  for (PetscInt i = 0; i < *size; i++) *maxnumprocs = PetscMax(*maxnumprocs, snumprocs[i]);
  called = PETSC_TRUE;
}

PETSC_EXTERN void islocaltoglobalmappinggetinfo_(ISLocalToGlobalMapping *mapping, PetscInt *size, PetscInt *procs, PetscInt *numprocs, PetscInt *indices, PetscErrorCode *ierr)
{
  if (called == PETSC_FALSE) {
    *ierr = PETSC_ERR_ARG_WRONGSTATE;
    return;
  }
  *ierr = PetscArraycpy(procs, sprocs, *size);
  if (*ierr) return;
  *ierr = PetscArraycpy(numprocs, snumprocs, *size);
  if (*ierr) return;
  for (PetscInt i = 0; i < *size; i++) {
    for (PetscInt j = 0; j < numprocs[i]; j++) indices[i + (*size) * j] = sindices[i][j];
  }
  *ierr = ISLocalToGlobalMappingRestoreInfo(*mapping, size, &sprocs, &snumprocs, &sindices);
  if (*ierr) return;
  called = PETSC_FALSE;
}
