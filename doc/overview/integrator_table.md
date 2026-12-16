(integrator_table)=

# Summary of Time Integrators Available In PETSc

```{list-table} Time integration schemes
:name: tab_TSPET
:header-rows: 1

* - TS Name
  - Reference
  - Class
  - Type
  - Order
* - euler
  - forward Euler
  - one-step
  - explicit
  - $1$
* - ssp
  - multistage SSP {cite}`ketcheson_2008`
  - Runge-Kutta
  - explicit
  - $\le 4$
* - rk*
  - multiscale
  - Runge-Kutta
  - explicit
  - $\ge 1$
* - beuler
  - backward Euler
  - one-step
  - implicit
  - $1$
* - cn
  - Crank-Nicolson
  - one-step
  - implicit
  - $2$
* - theta*
  - theta-method
  - one-step
  - implicit
  - $\le 2$
* - bdf
  - Backward Differentiation Formulas
  - one-step
  - implicit
  - $\le 6$
* - cvodebdf
  - Backward Differentiation Formulas implemented in SUNDIALS CVODE
  - multistep
  - implicit
  - $\le 5$
* - cvodeadams
  - Adams methods implemented in SUNDIALS CVODE
  - multistep
  - implicit
  - $\le 12$
* - alpha
  - alpha-method {cite}`jansen_2000`
  - one-step
  - implicit
  - $2$
* - glle
  - general linear {cite}`butcher_2007`
  - multistep-multistage
  - implicit
  - $\le 3$
* - eimex
  - extrapolated IMEX {cite}`constantinescu_a2010a`
  - one-step
  - IMEX
  - $\ge 1$, adaptive
* - dirk
  - DIRK
  - diagonally implicit Runge-Kutta
  - implicit
  - $\ge 1$
* - arkimex
  - See {any}`tab_IMEX_RK_PETSc`
  - IMEX Runge-Kutta
  - IMEX
  - $1-5$
* - rosw
  - See {any}`tab_IMEX_RosW_PETSc`
  - Rosenbrock-W
  - linearly implicit
  - $1-4$
* - glee
  - See {any}`tab_IMEX_GLEE_PETSc`
  - GL with global error
  - explicit and implicit
  - $1-3$
* - mprk
  - Multirate Partitioned Runge-Kutta
  - multirate
  - explicit
  - $2-3$
* - basicsymplectic
  - Basic symplectic integrator for separable Hamiltonian
  - semi-implicit Euler and Velocity Verlet
  - explicit
  - $1-2$
* - irk
  - fully implicit Runge-Kutta
  - Gauss-Legendre
  - implicit
  - $2s$
```

```{bibliography} /petsc.bib
:filter: docname in docnames
```
