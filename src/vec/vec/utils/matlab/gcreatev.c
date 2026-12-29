#include <petscvec.h> /*I "petscvec.h" I*/
#include <petsc/private/petscimpl.h>

#include <engine.h> /* MATLAB include file */
#include <mex.h>    /* MATLAB include file */

PETSC_EXTERN PetscErrorCode VecMatlabEnginePut_Default(PetscObject obj, void *mengine)
{
  PetscInt           n;
  Vec                vec = (Vec)obj;
  const PetscScalar *array;
  mxArray           *mat;

  PetscFunctionBegin;
  PetscCall(VecGetArrayRead(vec, &array));
  PetscCall(VecGetLocalSize(vec, &n));
  mat = mxCreateDoubleMatrix(n, 1, PetscDefined(USE_COMPLEX) ? mxCOMPLEX : mxREAL);
  PetscCall(PetscArraycpy(mxGetPr(mat), array, n));
  PetscCall(PetscObjectName(obj));
  engPutVariable((Engine *)mengine, obj->name, mat);

  PetscCall(VecRestoreArrayRead(vec, &array));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode VecMatlabEngineGet_Default(PetscObject obj, void *mengine)
{
  PetscInt     n;
  Vec          vec = (Vec)obj;
  PetscScalar *array;
  mxArray     *mat;

  PetscFunctionBegin;
  PetscCall(VecGetArray(vec, &array));
  PetscCall(VecGetLocalSize(vec, &n));
  mat = engGetVariable((Engine *)mengine, obj->name);
  PetscCheck(mat != NULL, PETSC_COMM_SELF, PETSC_ERR_LIB, "Unable to get object %s from matlab", obj->name);
  PetscCall(PetscArraycpy(array, mxGetPr(mat), n));
  PetscCall(VecRestoreArray(vec, &array));
  PetscFunctionReturn(PETSC_SUCCESS);
}
