-include ../../../../../../petscdir.mk
# Configure never defines this macro, so libpetsc excludes icvode.c. config/gmakefile.sundials compiles it into libpetscsundials.
#requirespackage   'PETSC_HAVE_SUNDIALS_INSTALLED'

MANSEC   = TS

include ${PETSC_DIR}/lib/petsc/conf/variables
include ${PETSC_DIR}/lib/petsc/conf/rules_doc.mk
