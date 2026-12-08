#pragma once

#include <petscmat.h>

typedef struct {
  PetscInt  Nv;       /* number of vertices */
  PetscInt  Ne;       /* number of elements */
  PetscInt  n;        /* dimension of the resulting linear system; size of the Jacobian */
  PetscInt *vertices; /* list of vertices for each element */
  PetscInt *coo;      /* offset into the matrices COO array for the start of each element stiffness */
} FEStruct;

EXTERN_C_BEGIN
PetscErrorCode FillMatrixKokkosCOO(FEStruct *, Mat);
PetscErrorCode FillMatrixCUDACOO(FEStruct *, Mat);
EXTERN_C_END
