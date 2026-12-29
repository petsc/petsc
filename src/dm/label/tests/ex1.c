#include <petscdmlabel.h>

static PetscErrorCode CheckStableValues(PetscBool nonempty)
{
  DMLabel         label;
  IS              valueIS;
  const PetscInt *values;
  PetscInt        nvalues;

  PetscFunctionBegin;
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "test", &label));
  for (PetscInt p = 0; p < 8; ++p) PetscCall(DMLabelSetValue(label, p, p));
  if (nonempty) PetscCall(DMLabelGetNonEmptyStratumValuesIS(label, &valueIS));
  else PetscCall(DMLabelGetValueIS(label, &valueIS));
  PetscCall(ISGetLocalSize(valueIS, &nvalues));
  PetscCall(ISGetIndices(valueIS, &values));
  PetscCheck(nvalues == 8, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Unexpected number of label values: %" PetscInt_FMT, nvalues);
  PetscCall(DMLabelClearValue(label, 0, 0));
  PetscCall(DMLabelSetValue(label, 0, 200));
  for (PetscInt i = 0; i < nvalues; ++i) PetscCheck(values[i] == i, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Value IS changed at index %" PetscInt_FMT, i);
  PetscCall(ISRestoreIndices(valueIS, &values));
  PetscCall(ISDestroy(&valueIS));
  PetscCall(DMLabelDestroy(&label));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(CheckStableValues(PETSC_FALSE));
  PetscCall(CheckStableValues(PETSC_TRUE));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: valueis
    nsize: 1

TEST*/
