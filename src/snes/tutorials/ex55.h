#pragma once
#include <petscdmda.h>

/*
   User-defined application context - contains data needed by the
   application-provided call-back routines, FormJacobianLocal() and
   FormFunctionLocal().
*/
typedef struct AppCtx AppCtx;
struct AppCtx {
  PetscReal  param; /* test problem parameter */
  PetscInt   m, n;  /* MMS3 parameters */
  PetscCount ncoo;  /* support for coo setvalues only */
  PetscErrorCode (*mms_solution)(AppCtx *, const DMDACoor2d *, PetscScalar *);
  PetscErrorCode (*mms_forcing)(AppCtx *, const DMDACoor2d *, PetscScalar *);
};

EXTERN_C_BEGIN
PetscErrorCode FormFunctionLocalVec(DMDALocalInfo *, Vec, Vec, AppCtx *);
PetscErrorCode FormObjectiveLocalVec(DMDALocalInfo *, Vec, PetscReal *, AppCtx *);
PetscErrorCode FormJacobianLocalVec(DMDALocalInfo *, Vec, Mat, Mat, AppCtx *);
EXTERN_C_END
