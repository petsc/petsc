#include <petsc/private/petscimpl.h>
#include <petscts.h> /*I "petscts.h" I*/

/*@
  TSCVodeSetConstraints - Sets constraints on the solution using `CVodeSetConstraints()`

  Logically Collective

  Input Parameters:
+ ts          - timestepping context
- constraints - vector whose entries indicate the constraints on the solution for that vector entry,
                see `CVodeSetConstraints()` for the meaning of the entries

  Level: intermediate

  Note:
  `constraints` is referenced internally via `PetscObjectReference()`. CVODE copies its entries in `TSSetUp()`, or in this call if the `TS` is already set up. Later changes to the entries take effect only when the `TS` is set up again, for example after `TSReset()`.

  You can destroy the vector immediately after making this call.

.seealso: [](sec_sundials), `TSCVodeSetOrder()`, `TS`, `TSCVODEADAMS`, `TSCVODEBDF`, `TSCVodeGetConstraints()`
@*/
PetscErrorCode TSCVodeSetConstraints(TS ts, Vec constraints)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(ts, TS_CLASSID, 1);
  PetscValidHeaderSpecific(constraints, VEC_CLASSID, 2);
  PetscTryMethod(ts, "TSCVodeSetConstraints_C", (TS, Vec), (ts, constraints));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  TSCVodeGetConstraints - Gets constraints set with `TSCVodeSetConstraints()`

  Not Collective

  Input Parameter:
. ts - timestepping context

  Output Parameter:
. constraints - vector whose entries indicate the constraints on the solution for that vector entry,
                see `CVodeSetConstraints()` for the meaning of the entries

  Level: intermediate

  Note:
  `constraints` is `NULL` if no constraints were set. Do not destroy this vector or change its values.

.seealso: [](sec_sundials), `TSCVodeSetOrder()`, `TS`, `TSCVODEADAMS`, `TSCVODEBDF`, `TSCVodeSetConstraints()`
@*/
PetscErrorCode TSCVodeGetConstraints(TS ts, Vec *constraints)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(ts, TS_CLASSID, 1);
  PetscAssertPointer(constraints, 2);
  PetscUseMethod(ts, "TSCVodeGetConstraints_C", (TS, Vec *), (ts, constraints));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  TSCVodeSetOrder - Sets the maximum order of the `TSCVODEADAMS` and `TSCVODEBDF` methods

  Logically Collective

  Input Parameters:
+ ts    - timestepping context
- order - maximum order of the method

  Options Database Key:
. -ts_cvode_order order - select the order

  Level: intermediate

  Note:
  The maximum order supported, which is also the default, is 12 for `TSCVODEADAMS` and 5 for `TSCVODEBDF`.

.seealso: [](sec_sundials), `TSCVodeGetOrder()`, `TS`, `TSCVODEADAMS`, `TSCVODEBDF`, `TSBDFSetOrder()`
@*/
PetscErrorCode TSCVodeSetOrder(TS ts, PetscInt order)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(ts, TS_CLASSID, 1);
  PetscValidLogicalCollectiveInt(ts, order, 2);
  PetscTryMethod(ts, "TSCVodeSetOrder_C", (TS, PetscInt), (ts, order));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  TSCVodeGetOrder - Gets the maximum order of the `TSCVODEADAMS` and `TSCVODEBDF` methods

  Not Collective

  Input Parameter:
. ts - timestepping context

  Output Parameter:
. order - maximum order of the method

  Level: intermediate

.seealso: [](sec_sundials), `TSCVodeSetOrder()`, `TS`, `TSCVODEADAMS`, `TSCVODEBDF`, `TSBDFGetOrder()`
@*/
PetscErrorCode TSCVodeGetOrder(TS ts, PetscInt *order)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(ts, TS_CLASSID, 1);
  PetscAssertPointer(order, 2);
  PetscUseMethod(ts, "TSCVodeGetOrder_C", (TS, PetscInt *), (ts, order));
  PetscFunctionReturn(PETSC_SUCCESS);
}
