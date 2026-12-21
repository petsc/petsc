#include <petscsystypes.h>
#if PetscDefined(HAVE_MPIUNI)
  #undef MPI_SUCCESS
#endif
#if PetscDefined(HAVE_P4EST)
  #include <p4est_to_p8est.h>
#endif
#if PetscDefined(HAVE_MPIUNI)
  #define MPI_SUCCESS 0
#endif

#include "pforest.h"
