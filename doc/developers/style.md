(style)=

# PETSc Style and Usage Guide

The PETSc team uses certain conventions to make the source code
consistent and easier to maintain. We will interchangeably use the
terminology *subclass*, *implementation*, or *type* [^footnote-1] to refer to a
concrete realization of an abstract base class. For example,
`KSPGMRES` is a type for the base class `KSP`.

## Names

Consistency of names for variables, functions, and so on is extremely
important. We use several conventions

01. All function names and enum types consist of acronyms or words, each
    of which is capitalized, for example, `KSPSolve()` and
    `MatGetOrdering()`.

02. All enum elements and macro variables are named with all capital
    letters. When they consist of several complete words, there is an
    underscore between each word. For example, `MAT_FINAL_ASSEMBLY`.

03. PETSc objects, whose `struct` definitions begin with `PETSCHEADER`,
    are named using the format `_p_<petscobjectname>`; the `_p_` prefix is
    reserved for these objects. Other objects defined by `struct`s may use
    the format `_n_<objectname>`, but this convention is not strictly
    enforced.

04. Functions that are private to PETSc (not callable by the application
    code) are either implementations of a public operation or helpers.

    - An implementation is a function that a public operation dispatches
      to. It ends in an implementation suffix. For example,
      `MatMult_SeqAIJ()` implements `MatMult()`. It keeps this name
      whether or not other files call it.
    - Any other private function is a helper. An undocumented helper used
      only in its own source file ends in an underscore and a word that
      describes it (`_*`), or in `_Private` if no such word fits. For
      example, `PetscWeakFormView()` calls the helper
      `PetscWeakFormView_Ascii()` for ASCII viewers.

    In addition, functions that are not intended for use outside of a
    particular file are declared `static`. Also, see the item
    on symbol visibility in {ref}`usage_of_petsc_functions_and_macros`.

    A new helper function, macro, enum, or struct that more than one source
    file uses needs a developer-level manual page (`Level: developer`, see
    {ref}`manual_page_format`), not a plain comment. Give each such helper a
    descriptive name with no underscore suffix, such as `KSPCheckPCMPI()`.
    This naming rule does not apply to uppercase macro names, which follow
    item 02. Implementation data structs, such as `Mat_SeqAIJ`, are not
    helpers. Put
    `// PetscClangLinter pragma disable: -fdoc-internal-linkage` immediately
    before the manual-page block of a documented `PETSC_INTERN` or `static`
    function, as `KSPCheckPCMPI()` does.

05. Function names in structures (for example, `_matops`) are the same
    as the base application function name without the object prefix and
    in lowercase. For example, `MatMultTranspose()` has a
    structure name of `multtranspose`.

06. Names of implementations of class functions should begin with the
    function name, an underscore, and the name of the implementation, for
    example, `KSPSolve_GMRES()`.

07. Each application-usable function begins with the name of the class
    object, followed by any subclass name, for example,
    `ISInvertPermutation()`, `MatMult()`, or
    `KSPGMRESSetRestart()`.

08. Functions that PETSc provides as defaults for user-providable
    functions end with `Default` (for example, `PetscSignalHandlerDefault()`).

09. Options database keys are lower case, have an underscore between
    words, and match the function name associated with the option without
    the word “set” or “get”, for example, `-ksp_gmres_restart`.

10. Specific `XXXType` values (for example, `MATSEQAIJ`) do not have
    an underscore in them unless they refer to another package that uses
    an underscore, for example, `MATSOLVERSUPERLU_DIST`.

11. Typedefs for functions should end in `Fn` as in, for example, `SNESFunctionFn`.

12. Use the phrase `infinity or NaN` not `NaN or infinity`.

13. Use the abbreviation `NaN` for Not-a-Number.

(stylepetsccount)=

## PETSc and standard datatypes

1. `PetscInt` is generally used for array indices, and array lengths. It
   is a signed 32-bit or 64-bit `int` depending on the `./configure` option
   `--with-64-bit-indices`. There is the possibility of integer overflow with the
   32-bit version.

2. `PetscCount` is `ptrdiff_t`, (on 64-bit systems it is 64-bits) and should be used for array sizes (number of entries)
   and indices that may become large. `PetscIntCast()` should always be used when converting
   to `PetscInt` from `PetscCount`. Since, in most configurations an array of `PetscCount` requires twice the memory
   of an array of `PetscInt` most index arrays (such as `ISGetIndices()` use `PetscInt`,
   when these arrays get too large then `--with-64-bit-indices` must be used to
   `./configure` PETSc. In most cases it is appropriate to use `PetscCount` in lieu of `PetscInt64`.

3. `size_t` is used for variables that contain the amount of memory, generally in bytes.
   It should **not** be used for the number of
   entries in an array, or to index into an array, that should be `PetscCount`, or `PetscInt`.
   Though `size_t` is unsigned and hence can have values larger than those that can be stored
   in a `PetscCount` those sizes will never be reached in practice so it is ok to cast with `(PetscCount)`
   from a `size_t` variable to a `PetscCount` variable, but **not** a `PetscInt`.
   One should not blindly cast from a `PetscCount` or a `PetscInt`
   to `size_t` since, when the value is negative, it will produce garbage.

4. **Never** blindly put in a cast from a potentially longer (in number of bits) to a shorter integer such as

   ```
   PetscInt64 a
   PetscInt b
   b = (PetscInt)a
   ```

   simply to prevent a compiler warning. Use the appropriate PETSc cast function unless you
   absolutely know the value will fit in the lesser number of bits.

5. MPI 4.0 supports the use of `MPI_Count` (large count) for many MPI functions that previously used `int` in a new API where the MPI function
   names end in `_c`. Since not all installed MPI implementations have such support, use `MPIU_XXX()` routines
   that use `PetscCount` for count arguments and use the large count MPI versions when possible.
   When not possible they first check the size of the input count arguments and error if they
   will not fit in the MPI required `int`, if they fit then the standard MPI functions are automatically called.

   ```
   sizeof(MPI_Count) >= sizeof(PetscCount) >= sizeof(PetscInt)
   sizeof(PetscInt64) >= sizeof(PetscCount) >= sizeof(PetscInt)
   sizeof(MPI_Count) may be strictly greater than sizeof(PetscInt64)
   ```

## Coding Conventions and Style

Within the PETSc source code, we adhere to the following guidelines so
that the code is uniform and easily maintained.

### C Formatting

The `.clang-format` file in the PETSc root directory controls the white space and basic layout. You can run the formatter in the entire repository with `make clangformat`. All merge requests must be properly formatted; this is automatically checked for merge requests with `make checkclangformat`.

Even with the use of `clang-format` there are still many decisions about code formatting that must be constantly made. A subset of these is automatically checked for merge requests with `make checkbadSource`.

01. The prototypes for functions in the include files should not include the names of the
    function arguments. For example,

    ```
    PETSC_EXTERN PetscErrorCode MyFunction(PetscInt); // Correct
    PETSC_EXTERN PetscErrorCode MyFunction(PetscInt argumentname); // Incorrect
    ```

    However the `typedef` declaration of function types must include the names of the function argument. For example,

    ```
    PETSC_EXTERN_TYPEDEF typedef PetscErrorCode MyFunctionFn(PetscInt); // Incorrect
    PETSC_EXTERN_TYPEDEF typedef PetscErrorCode MyFunctionFn(PetscInt argumentname); // Correct
    ```

02. All local variables of a particular type (for example, `PetscInt`) should be listed
    on the same line if possible; otherwise, they should be listed on adjacent lines. Note
    that pointers of different arity (levels of indirection) are considered to be different types. `clang-format` automatically
    handles the indenting shown below.

    ```
    // Correct
    PetscInt   a, b, c;
    PetscInt  *d, *e;
    PetscInt **f;

    // Incorrect
    PetscInt a, b, c, *d, *e, **f;
    ```

03. Local variables should be initialized in their declaration when possible

    ```
    // Correct
    PetscInt a = 11;

    PetscFunctionBegin;
    // use a

    // Incorrect
    PetscInt a;

    PetscFunctionBegin;
    a = 11;
    // use a
    ```

04. All PETSc subroutine code blocks *must* start with a single blank line between the local variable
    declarations followed by `PetscFunctionBegin`.

    ```
    // Correct
    PetscInt x;

    PetscFunctionBegin;

    // Incorrect
    PetscInt x;
    PetscFunctionBegin;

    // Incorrect
    PetscInt x;
    y = 11;
    ```

05. Functions in PETSc examples, including `main()` should have `PetscFunctionBeginUser` as the first line after the local variable declarations.

06. PETSc functions that begin `PetscFunctionBegin` must always return via `PetscFunctionReturn()`, or `PetscFunctionReturnVoid()`, not `return`. If the function returns a `PetscErrorCode`, then it must always return with `PetscFunctionReturn(PETSC_SUCCESS)`.

07. Functions that do use return should use `return xx;` rather than `return(xx);`

08. All PETSc function calls must have their return value checked for errors using the
    `PetscCall()` macro. This should be wrapped around the function in question.

    ```
    PetscCall(MyFunction(...)); // Correct
    PetscErrorCode ierr = MyFunction(...);PetscCall(ierr); // Incorrect
    ```

    The only exceptions to this rule are begin-end style macros which embed local variables
    or loops as part of their expansion
    (e.g. `PetscOptionsBegin()`/`PetscOptionsEnd()`). These handle errors internally
    and do not need error checking.

    ```
    // Correct
    PetscOptionsBegin(...);
    PetscOptionsEnd();
    ```

    As a rule, always try to wrap the function first; if this fails to compile, you do
    not need to add the error checking.

    Calls to external package functions are generally made with `PetscCallExternal()` or its variants that are specialized for particular packages, for example `PetscCallBLAS()`

09. Single operation `if` and `else` commands should not be wrapped in braces. They should be done as follows,

    ```
    if ( ) XXXX;
    else YYY;
    ```

    not

    ```
    if ( ) {XXXX;}
    else {YYY;}
    ```

    When the controlled statement is a `for` or `while` loop, place it on its own line below the `if` or `else`:

    ```
    if ( )
      for ( ; ; ) XXXX;
    else
      while ( ) YYY;
    ```

    `do { ... } while`, `switch`, and a plain single statement (including `else if`) are unaffected and stay on the same line.

    Braces around the `if` or `else` body are acceptable when the controlled statement contains a braced block, such as a loop with a multi-statement body:

    ```
    if ( ) {
      for ( ; ; ) {
        XXXX;
        YYY;
      }
    }
    ```

10. Do not leave sections of commented-out code or dead source code protected with `ifdef foo` in the source files.

11. Use classic block comments (`/* There must be a space before the first word in the comment and a space at the end */`,
    (`/*Do not do this*/`) for multi-line comments, and `// Comment` for single-line comments in source files.

12. Do not put a `*` at the beginning or end of each line of a multi-line comment.

13. Do not use `/* ---- ... ----- */` or similar constructs to separate parts of source code files.

14. Use appropriate grammar and spelling in the comments.

15. All variables must be declared at the beginning of the code block (C90
    style), never mixed in with code. However, when variables are only used in a limited
    scope, it is encouraged to declare them in that scope. For example:

    ```
    if (cond) {
      PetscScalar *tmp;

      PetscCall(PetscMalloc1(10, &tmp));
      // use tmp
      PetscCall(PetscFree(tmp));
    }
    ```

    The only exception to this is variables used exclusively within a `for` loop, which must
    be declared inside the loop initializer:

    ```
    // Correct
    for (PetscInt i = 0; i < n; ++i) {
      // loop body
    }
    ```

    ```
    // Correct, variable used outside of loop
    PetscInt i;
    ```

    ```
    for (i = 0; i < n; ++i) {
      // loop body
    }
    j = i;
    ```

    ```
    // Incorrect
    PetscInt i;
    ...
    for (i = 0; i < n; ++i) {
      // loop body
    }
    ```

16. Developers can use // to split very long lines when it improves code readability. For example

    ```
    f[j][i].omega = xdot[j][i].omega + uxx + uyy //
                  + (vxp * (u - x[j][i - 1].omega) + vxm * (x[j][i + 1].omega - u)) * hy //
                  + (vyp * (u - x[j - 1][i].omega) + vym * (x[j + 1][i].omega - u)) * hx //
                  - .5 * grashof * (x[j][i + 1].temp - x[j][i - 1].temp) * hy;
    ```

17. The use of `// clang-format off` is allowed in the source code but should only be used when necessary. It should not
    be used when trailing // to split lines works.

    ```
    // clang-format off
    f ...
    // clang-format on
    ```

18. `size` and `rank` should be used exclusively for the results of `MPI_Comm_size()` and `MPI_Comm_rank()` and other variable names for these values should be avoided unless necessary.

19. Do not introduce `MPI_Comm` variables solely to hold `PETSC_COMM_WORLD` or `PETSC_COMM_SELF`. Use these constants directly at each call site. A variable is appropriate only when the communicator may differ from those constants (for example, it is extracted from an object or passed in as an argument).

### C Usage

01. Do not use language features that are not in the intersection of C99, C++11, and MSVC
    v1900+ (Visual Studio 2015). Examples of such banned features include variable-length arrays.
    Note that variable-length arrays (including VLA-pointers) are not supported in C++ and
    were made optional in C11. You may use designated initializers via the
    `PetscDesignatedInitializer()` macro.

02. Array and pointer arguments where the array values are not changed
    should be labeled as `const` arguments.

03. Scalar values passed to functions should *never* be labeled as
    `const`.

04. Subroutines that would normally have a `void **` argument to return
    a pointer to some data should be prototyped as `void *`.
    This prevents the caller from having to put a `(void **)` cast in
    each function call. See, for example, `DMDAVecGetArray()`. See also 11 of this section.

05. Do not use the `register` directive.

06. Compare pointers and `PetscBool` values explicitly instead of relying on an implicit truth test. For a pointer, use `if (v == NULL)` or `if (v != NULL)`, not `if (!v)` or `if (v)`. For a `PetscBool`, use `if (flg == PETSC_TRUE)` or `if (flg == PETSC_FALSE)`, not `if (flg)` or `if (!flg)`.

07. In C and C++ code, avoid `#ifdef` or `#ifndef` when possible. Rather, use `#if defined`
    or `#if !defined`. Better, use `PetscDefined()` (see below). For header guards, use
    `#pragma once` (see 08).

    Fortran sources and headers use a different rule. Use `#if defined` to test that a
    macro is defined, and `#ifndef` to test that it is not defined. Do not use `#ifdef` or
    `!defined`. To combine a not-defined test with other tests, nest an `#ifndef` block.
    The Fortran dependency scanner of CMake's Makefile generator does not recognize
    `#if !defined` header guards. Before CMake 4.2, the include cycles of the `finclude`
    headers make it hang.

08. C and C++ headers use `#pragma once` as the header guard. This must be the very first
    non-comment line of the file. There must be no leading or trailing empty (non-comment)
    lines in the header. For example, do

    ```
    /*
      It's OK to have

      comments
    */
    // before the guard
    #pragma once

    // OK, other headers included after the guard
    #include <petscdm.h>
    #include <petscdevice.h>

    // OK, other preprocessor symbols defined after the guard
    #define FOO_BAR_BAZ

    // OK, regular symbols defined after the guard
    typedef struct _p_PetscFoo *PetscFoo;
    ...
    ```

    Do not do

    ```
    // ERROR, empty lines at the beginning of the header



    // ERROR, included other headers before the guard
    #include <petscdm.h>
    #include <petscdevice.h>

    // ERROR, defined other preprocessor symbols before the guard
    #define FOO_BAR_BAZ

    // ERROR, defined regular symbols before the guard
    typedef struct _p_PetscFoo *PetscFoo;

    #pragma once
    ```

    Fortran headers that need a guard, such as the `finclude` headers, use `#ifndef` and
    `#define` instead of `#pragma once` (see 07).

09. Never use system random number generators such as `rand()` in PETSc
    code or examples because these can produce different results on
    different systems, thus making portability testing difficult. Instead,
    use `PetscRandom` which produces the same results regardless
    of the system used.

10. Variadic macros may be used in PETSc, but must work with MSVC v1900+ (Visual Studio
    2015). Most compilers have conforming implementations of the C99/C++11 rules for
    `__VA_ARGS__`, but MSVC's implementation is not conforming and may need workarounds.
    See `PetscDefined()` for an example of how to work around MSVC's limitations to write
    a macro that is usable in both.

11. Context variables are declared as `PetscCtx` which is a typedef for `void *`. When
    context variables are returned as function arguments they are declared as `PetscCtxRt`
    which is also a typedef for `void *`. See also 4 of this section. See, for example, `SNESSetApplicationContext()`
    and `SNESGetApplicationContext()`. The `PetscCtx` and `PetscCtxRt` are used to
    provide the Fortran bindings automatically for functions that take contexts. In Fortran,
    the context must be a Fortran derived type, `type(xxx)`.

12. In the body of a function-like macro, parenthesize each argument where surrounding operators
    could change its parse; a complete call argument needs none. Never parenthesize operands of
    `#` or `##`, or an argument used as a type; see `PetscConcat_()` and
    `PetscObjectParameterDeclare()`.

(usage_of_petsc_functions_and_macros)=

### Usage of PETSc Functions and Macros

01. Lengthy conditional preprocessor blocks should mark any `#else` or `#endif`
    directives with a comment containing (or explaining) either the boolean condition or
    the macro's name if the first directive tests whether one is defined. One
    should be able to read any part of the macroblock and find or deduce the
    initial `#if`. That is:

    ```
    #if defined(MY_MACRO)
    // many lines of code
    #else // MY_MACRO (use name of macro)
    // many more lines of code
    #endif // MY_MACRO

    #if MY_MACRO > 10
    // code
    #else // MY_MACRO < 10
    // more code
    #endif // MY_MACRO > 10
    ```

02. Public PETSc include files, `petsc*.h`, should not reference
    private PETSc `petsc/private/*impl.h` include files.

03. Public and private PETSc include files cannot reference include files
    located in the PETSc source tree.

04. All public functions must sanity-check their arguments using the appropriate
    `PetscValidXXX()` macros. These must appear between `PetscFunctionBegin` and
    `PetscFunctionReturn()` For example

    ```
    PetscErrorCode PetscPublicFunction(Vec v, PetscScalar *array, PetscInt collectiveInt)
    {
      PetscFunctionBegin;
      PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
      PetscAssertPointer(array, 2);
      PetscValidLogicalCollectiveInt(v, collectiveInt, 3);
      ...
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    ```

    See `include/petsc/private/petscimpl.h` and search for "PetscValid" to see all
    available checker macros.

05. When possible, use `PetscDefined()` instead of preprocessor conditionals.
    For example, use:

    ```
    if (PetscDefined(USE_DEBUG)) { ... }
    ```

    instead of:

    ```
    #if defined(PETSC_USE_DEBUG)
      ...
    #endif
    ```

    The former usage allows syntax and type-checking in all configurations of
    PETSc, whereas the latter needs to be compiled with and without debugging
    to confirm that it compiles.

06. *Never* put a function call in a `return` statement; do not write

    ```
    PetscFunctionReturn( somefunction(...) ); /* Incorrect */
    ```

07. Do *not* put a blank line immediately after `PetscFunctionBegin;`
    or a blank line immediately before `PetscFunctionReturn(PETSC_SUCCESS);`.

08. Do not include `assert.h` in PETSc source code. Do not use
    `assert()`, it doesn’t play well in the parallel MPI world.
    You may use `PetscAssert()` where appropriate. See `PetscCall()` documentation
    for guidance of when to use `PetscCheck()` vs. `PetscAssert()`.

09. Make error messages short but informative. The user should be able to reasonably
    diagnose the greater problem from your error message.

10. Except in code that may be called before PETSc is fully initialized,
    always use `PetscMallocN()` (for example, `PetscMalloc1()`),
    `PetscCallocN()`, `PetscNew()`, and `PetscFree()`, not
    `malloc()` and `free()`.

11. MPI routines and macros that are not part of the 2.1 standard
    should not be used in PETSc without appropriate `configure`
    checks and `#if PetscDefined()` checks. Code should also be provided
    that works if the MPI feature is not available; for example,

    ```
    #if PetscDefined(HAVE_MPI_REDUCE_LOCAL)
      PetscCallMPI(MPI_Reduce_local(inbuf, inoutbuf, count, MPIU_INT, MPI_SUM));
    #else
      PetscCallMPI(MPI_Reduce(inbuf, inoutbuf, count, MPIU_INT, MPI_SUM, 0, PETSC_COMM_SELF));
    #endif
    ```

12. Do not introduce PETSc routines that provide essentially the same
    functionality as an available MPI routine. For example, do not write
    a routine `PetscGlobalSum()` that takes a scalar value and performs
    an `MPI_Allreduce()` on it. Instead, use the MPI routine
    `MPI_Allreduce()` directly in the code.

    For `MPIU_Allreduce()`, prefer `MPI_IN_PLACE` when the receive buffer is
    writable and can be initialized with the local contribution before the
    collective. Do not introduce a separate auxiliary send buffer solely for
    the reduction; retain one when the receive buffer cannot safely hold the
    local contribution.

13. Never use a local variable counter such as `PetscInt flops = 0;` to
    accumulate flops and later pass the total to `PetscLogFlops()`.
    Use `PetscCall(PetscLogFlops(n));` directly where the flops occur.

14. Library symbols meant to be directly usable by the user should be declared
    `PETSC_EXTERN` in their respective public header file. Symbols intended for internal use should instead be declared `PETSC_INTERN`. Note that doing so is
    unnecessary in the case of symbols local to a single translation unit; these should
    be declared `static`. PETSc can be configured to build a separate shared
    library for each top-level class (`Mat`, `Vec`, `KSP`, and so on), and that plugin
    implementations of these classes can be included as separate shared libraries; thus,
    otherwise private symbols may need to be marked `PETSC_SINGLE_LIBRARY_INTERN`. For
    example

    - `MatStashCreate_Private()` is marked `PETSC_INTERN` as it is used
      across compilation units, but only within the `Mat` package (new
      shared helpers need a developer manual page and a name with no
      underscore suffix, as item 04 of the Names section requires);
    - all functions, such as `KSPCreate()`, included in the public
      headers (`include/petsc*.h`) should be marked `PETSC_EXTERN`;
    - `VecLoad_Default()` is marked
      `PETSC_SINGLE_LIBRARY_INTERN` as it may be used across library boundaries, but is
      not intended to be visible to users;

15. Before removing or renaming an API function, type, or enumerator,
    `PETSC_DEPRECATED_XXX()` should be used in the relevant header file
    to indicate the new usage and the PETSc version number where the
    deprecation will first appear. The old function or type, with the
    deprecation warning, should remain for at least one major release. We do not remove support for the
    deprecated functionality unless there is a specific reason to remove it; it is not removed simply because
    it has been deprecated for "a long time."

    The function or type’s manual page should be updated (see {ref}`manual_page_format`).
    For example,

    ```
    typedef NewType OldType PETSC_DEPRECATED_TYPEDEF("Use NewType (since version 3.9)");

    PETSC_DEPRECATED_FUNCTION("Use NewFunction() (since version 3.9)") PetscErrorCode OldFunction();

    #define OLD_ENUMERATOR_DEPRECATED  OLD_ENUMERATOR PETSC_DEPRECATED_ENUM("Use NEW_ENUMERATOR (since version 3.9)")
    typedef enum {
      OLD_ENUMERATOR_DEPRECATED = 3,
      NEW_ENUMERATOR = 3
    } MyEnum;
    ```

    Note that after compiler preprocessing, the enum above would be transformed into something like

    ```
    typedef enum {
      OLD_ENUMERATOR __attribute__((deprecated)) = 3,
      NEW_ENUMERATOR = 3
    } MyEnum;
    ```

16. Before removing or renaming an options database key,
    `PetscOptionsDeprecated()` should be used for at least one major
    release. We do not remove support for the
    deprecated functionality unless there is a specific reason to remove it; it is not removed simply because
    it has been deprecated for "a long time."

17. The format strings in PETSc ASCII output routines, such as
    `PetscPrintf()`, take a `%" PetscInt_FMT "` for all PETSc variables of type `PetscInt`,
    not a `%d`.

18. All arguments of type `PetscReal` to PETSc ASCII output routines,
    such as `PetscPrintf()`, must be cast to `double`, for example,

    ```
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Norm %g\n", (double)norm));
    ```

19. When appropriate, ensure that each `XXXSetYYY()` function has a corresponding `XXXGetYYY()` function for obtaining
    the object or value that was set.

20. For `XXXGetYYY()` functions that temporarily provide a resource or object to the user, ensure, when appropriate, that there is
    a corresponding `XXXRestoreYYY()` to return that resource. See, for example, `VecGetArray()` and `VecRestoreArray()`.
    Note that the Fortran API sometimes has a restore API function that is not needed in C.

## GPU portability software layer

Because the CUDA and HIP programming interfaces are nearly identical in
structure (for example, `cudaMalloc()` and `hipMalloc()`), PETSc implements
its vector, matrix, and device-management support for both of these once, through a shared
abstraction called the CUDA-like Programming Model (CUPM), {cite}`mills2024`. A single
templated code path is specialized at compile time to either backend, so
features generally reach CUDA and HIP together and behave consistently across
them. The C preprocessor macro `PETSC_HAVE_CUPM` is defined whenever either backend is
available. CUPM is an internal implementation detail in the developer-level API rather than a user-facing API.

## Formatted Comments

PETSc uses formatted comments to generate documentation (manual pages).
The documentation is created using the Sowing package {cite}`gropp1993sowing2`, documentation
for Sowing and the formatting may be found at <http://wgropp.cs.illinois.edu/projects/software/sowing/>;
in particular, see the documentation for `doctext`. Currently, doctext produces Markdown files ending in `.md`,
which Sphinx later processes.

- `/*@`
  a formatted comment of a function.
  .
- `/*E`
  a formatted comment of an enum.
  .
- `/*S`
  a formatted comment for a data type such as
  `KSP`.
  .
- `/*J`
  a formatted comment for a string type such as
  `KSPType`.
  .
- `/*MC`
  a formatted comment of a CPP macro or enum value for documentation.

The Fortran interface files supplied manually by the developer go into the
directory `ftn-custom`, while those automatically generated
go into directories in the `$PETSC_ARCH/ftn` directory tree.

Each include file that contains formatted comments needs to have a line of the form

> ```
> /* SUBMANSEC = submansec (for example Sys) */
> ```

preceded by and followed by a blank line. For source code, this information is found in the makefile in that source code's directory in the format

> ```
> MANSEC   = DM
> SUBMANSEC= DMPlex
> ```

### Include file contents

PETSc provides public include C/C++ files for its API. Material for a particular aspect of PETSc is often split into two public include files with names of the form `petsc*.h`
and `petsc*types.h`. For example, `petscsys.h` and `petscsystypes.h`. The objective of using two files is to reduce the dependencies between include files which can
reduce compile times of PETSc in two ways:

- When only the `petsc*types.h` information is needed to compile a source file, the compiler does not need to spend time processing everything in `petsc*.h`. For example, since the
  solver APIs including
  `PC`, `KSP`, `SNES`, `TS` all use `DM` arguments, the source code for them must include `petscdmtypes.h` but, except for a very small number of source files, it does not need `petscdm.h`.

- When developing new code and adding new function APIs into an existing `petsc*.h`, only the source files that specifically need `petsc*.h` will get recompiled, those that use
  `petsc*types.h` do not, thus changing a five minute recompile to a minute. Again, this is exemplified with the solver APIs and `DM`.

In general, the `petsc*types.h` file contains the non-function pointer typedefs (for example, `typedef struct _p_DM *DM`), enums and non-function-like C preprocessing macros (for example,
`#define PETSC_DRAW_X "x"`). Function prototypes, function pointer typedefs (for example, `SNESFunctionFn`), and function-like C preprocessing macros
(for example, `#define PetscMalloc1()`) are in `petsc*.h`. Exceptions to these general rules may exist for a specific reason.

Each public header `petsc*.h` must include its corresponding `petsc*types.h`, if it exists, to ensure type definitions are available when the public header is included directly.

There should be no cycles in the include files, that is, no header should, directly or indirectly, include itself. The number of include files that a particular include file must
include should be minimized.

The options database and PETSc viewer APIs are an intentional exception to minimizing includes: because they are used pervasively throughout PETSc and application code, `petscsys.h`
includes `petscoptions.h` and `petscviewer.h` for the convenience of every file that includes `petscsys.h`. To keep this from creating a cycle, the two `#include` lines appear at the
*end* of `petscsys.h`, after all of its own declarations; `petscviewer.h` and `petscoptions.h` depend only on the basic `petsc*types.h` headers, never on the rest of `petscsys.h`, so by the
time they are processed `petscsys.h` is already complete.

Best not to put static inline functions in public `petsc*.h` include files unless they are truly needed for performance, or are for deprecated functions.
Putting an entire function into an include file requires possibly including multiple other
include files that would otherwise not need to be exposed in the include file.

(manual_page_format)=

### Manual Page Format

Each function, typedef, class, macro, enum, and so on in the public API
must include the following data, correctly formatted (see codes
section) to generate complete manual pages and (possibly) Fortran interfaces.
All entries below should be separated by blank lines. Except
where noted, add a newline after the section headings.

01. The item’s name, followed by a dash and brief (one-sentence)
    description.

02. If documenting a function implemented with a preprocessor macro
    (e.g., `PetscOptionsBegin()`), an explicit `Synopsis:` section
    noting the required header and the function signature.

03. If documenting a function, a description of the function’s
    “collectivity”.

    - `Not Collective` if the function need not be called on multiple (or possibly all) MPI
      processes
    - `Collective` if the function is a collective operation.
    - `Logically Collective; yyy must contain a common value`
      if the function is collective but does not require any actual
      synchronization (e.g., setting class parameters uniformly). Any
      argument yyy, which must have the same value on all ranks of the
      MPI communicator should be noted here.

04. If the function is not supported in Fortran, then after the collective information, on the same line,
    one should provide `; No Fortran support`.

05. If documenting a function with input parameters, a list of input
    parameter descriptions in an `Input Parameter(s):` section.

06. If documenting a function with output parameters, a list of output
    parameter descriptions in an `Output Parameter(s):` section.

07. If any input or output parameters are function pointers, they should be documented in the style

    ```console
    Calling sequence of `func()`:
    . arg - the integer argument description
    ```

08. When documenting a function or object that interacts with the options database, a
    list of options database keys in an `Options Database Key(s):`
    section.

    The standard format is

    ```
    -objectname_optionname variablename - text explaining the option
    ```

    When possible `variablename` should match the string used for declaring
    the variable in the manual pages. The default value may be provided at the end
    of the text.

    Optional arguments are indicated with

    ```
    -objectname_optionname [optionalvariablename] - text explaining the option
    ```

    When the option accepts a comma separated list of values this may be indicated
    with

    ```
    -objectname_optionname variablename1,variablename2 - text explaining the option
    ```

    Note there should be no spaces between the commas.

    For options with a small set of possible values one may use, for example,

    ```
    -objectname_optionname (true|false) - text explaining the option
    ```

    Note that in this situation a `variablename` is never provided and there
    should be no spaces around the pipes.

    Three periods may be used to indicate any number of additional possibilities, for example,

    ```
    -objectname_optionname p1,p2,...,pn - text explaining the option
    ```

    Never use etc to indicate more possibilities.

    Examples of a more complex form:

    ```
    -start_in_debugger [(noxterm)],[(gdb|lldb|...)]
    ```

    indicates one may use, for example, `-start_in_debugger`, or `-start_in_debugger noxterm`,
    or `-start_in_debugger gdb`, or `-start_in_debugger noxterm,gdb`.

    ```
    -objects_dump [(all)]
    ```

    indicates one may use either, `-objects_dump` or `-objects_dump all`.

09. `Level:` (no newline) followed by `beginner`,
    `intermediate`, `advanced`, `developer`, or `deprecated`. This
    should be listed before the various `Note(s):` sections.

10. (Optional) a `Note(s):` section containing in-depth discussion,
    technical caveats, special cases, and so on. If it is ambiguous
    whether returned pointers/objects need to be freed/destroyed by the
    user or not, this information should be mentioned here.

11. (If applicable) a `Fortran Note(s):` section detailing any relevant
    differences in calling or using the item from Fortran.

12. (If applicable) a `Developer Note(s):` section detailing any relevant
    information about the code for developers, for example, why a
    particular algorithm was implemented.

13. (If applicable) references should be indicated inline with \{cite}\`Bibtex-key\` where
    Bibtex-key is in the file `doc/petsc.bib`, as in the manual page for `PCFIELDSPLIT`.

14. `.seealso:` (no newline, no spaces to the left of this text), followed by a list of related manual
    pages. These manual pages should usually also point back to this
    manual page in their `.seealso:` sections. This is the final entry in the
    comment. There should be no blank line after the `.seealso:` items.

15. All PETSc functions that appear in a manual page (except the one in the header at the top) should be written as
    `` `Func()` `` or `` `Func`(args) `` with `Func` inside single back ticks and arguments, if any,
    in parentheses outside the ticks. All PETSc enum types and macros etc, should also be enclosed in single back tick marks.
    This includes each item listed in the `.seealso:` lines.

16. Every new API entry such as functions and typedefs must have a corresponding manual page. A merge request cannot be accepted
    without said manual pages.

17. Every new API entry such as functions and typedefs must be listed in the `doc/changes/dev.md` file. A merge request cannot be accepted
    without said entries in the `doc/changes/dev.md` file.

18. Mathematical formulas in documentation, both manual pages and MarkDown files, should be incorporated using LaTeX notation.
    There should be no white space between the equation and the enclosing $.
    Asterisks should not be used to indicate multiplication within LaTeX expressions.
    Use `\|` rather than `||` to indicate a norm within LaTeX expressions.

[^footnote-1]: Type also refers to the string name of the subclass.

### Makefile formatting

1. The line continuation character `"\"` should not have any spaces to its left or right

2. Avoid double spaces in makefile rules. For example `"cat file | tr ..."` not `"cat  file   |  tr ..."`

3. Single space after `";"` but not before it. For example `"make ex1; make ex2"` not `"make ex1 ;make ex2"`

### Spelling and Capitalization

1. Proper nouns, including Unix, Linux, X Windows, and Microsoft Windows, should be fully written and capitalized. This includes all operating systems.
   The Apple computer operating system is written as macOS.
2. Company names and product names should be capitalized.
3. Company names and terms that are traditionally all capitalized, for example, MATLAB, NVIDIA, and CUDA, should be all capitalized.
4. ARM is a family of processor designs, while Arm is the company that licenses them.
5. Unix should not be all capitalized.
6. Microsoft Windows should always be written out with two words. That is, it should not be shortened to Windows or MS Win etc.
7. CMake should be capitalized as shown.
8. BLAS and LAPACK are written in full capitalization.
9. Open MPI is written as two words.

## References

```{bibliography} /petsc.bib
:filter: docname in docnames
```
