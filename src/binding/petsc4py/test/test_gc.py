from petsc4py import PETSc
import os
import unittest
import gc
import weakref

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

# --------------------------------------------------------------------

## gc.set_debug((gc.DEBUG_STATS |
##               gc.DEBUG_LEAK) &
##              ~gc.DEBUG_SAVEALL)

# --------------------------------------------------------------------

PYSABI = os.path.basename(PETSc.__file__).split('.')[1] == 'abi3'


class BaseTestGC:
    def setUp(self):
        self.obj = self.CLASS().create(comm=PETSc.COMM_SELF)

    def tearDown(self):
        wref = self.make_weakref()
        self.assertTrue(wref() is self.obj)
        self.obj = None
        gc.collect()
        if PYSABI:
            # garbage collection is not supported
            # the weak reference is still alive
            self.assertTrue(wref() is not None)
            self.assertEqual(wref().getRefCount(), 1)
            wref().destroy()
        else:
            # the weak reference is gone
            self.assertTrue(wref() is None)
        del wref
        PETSc.garbage_cleanup()

    def make_weakref(self):
        return weakref.ref(self.obj)

    def testCycleInSelf(self):
        self.obj.setAttr('myself', self.obj)

    def testCycleInMethod(self):
        self.obj.setAttr('mymeth', self.obj.view)

    def testCycleInInstance(self):
        class A:
            pass

        a = A()
        a.obj = self.obj
        self.obj.setAttr('myinst', a)

    def testCycleInAllWays(self):
        self.testCycleInSelf()
        self.testCycleInMethod()
        self.testCycleInInstance()


# --------------------------------------------------------------------


class TestGCVec(BaseTestGC, unittest.TestCase):
    CLASS = PETSc.Vec


class TestGCVecSubType(TestGCVec):
    CLASS = type('_Vec', (PETSc.Vec,), {})


class TestGCMat(BaseTestGC, unittest.TestCase):
    CLASS = PETSc.Mat


class TestGCMatSubType(TestGCMat):
    CLASS = type('_Mat', (PETSc.Mat,), {})


class TestGCPC(BaseTestGC, unittest.TestCase):
    CLASS = PETSc.PC


class TestGCPCSubType(TestGCPC):
    CLASS = type('_PC', (PETSc.PC,), {})


class TestGCKSP(BaseTestGC, unittest.TestCase):
    CLASS = PETSc.KSP


class TestGCKSPSubType(TestGCKSP):
    CLASS = type('_KSP', (PETSc.KSP,), {})


class TestGCSNES(BaseTestGC, unittest.TestCase):
    CLASS = PETSc.SNES

    def testCycleInAppCtx(self):
        self.obj.setApplicationContext(self.obj)


class TestGCSNESSubType(TestGCSNES):
    CLASS = type('_SNES', (PETSc.SNES,), {})


class TestGCTS(BaseTestGC, unittest.TestCase):
    CLASS = PETSc.TS

    def testCycleInAppCtx(self):
        self.obj.setAppCtx(self.obj)


class TestGCTSSubType(TestGCTS):
    CLASS = type('_TS', (PETSc.TS,), {})

    def testCycleInAppCtx(self):
        self.obj.setAppCtx(self.obj)


class Context:
    def __init__(self, obj):
        self.obj = obj


class TestGarbageCleanupCycle(unittest.TestCase):
    def testNestedContexts(self):
        contexts = []
        obj = PETSc.Vec().create(comm=PETSc.COMM_WORLD)
        for _ in range(3):
            context = Context(obj)
            contexts.append(weakref.ref(context))
            obj = PETSc.Mat().createPython(
                (1, 1), context=context, comm=PETSc.COMM_WORLD
            )
        del context
        del obj
        PETSc.garbage_cleanup(PETSc.COMM_WORLD)
        self.assertTrue(all(context() is None for context in contexts))

    @unittest.skipIf(MPI is None, 'requires mpi4py')
    def testCommunicatorOnSomeRanks(self):
        mpicomm = MPI.COMM_WORLD.Dup()
        comm = PETSc.Comm(mpicomm)
        ksp = PETSc.KSP().create(comm=comm)
        pc = ksp.getPC()
        if comm.rank == 0:
            pc.destroy()
            pc = None
        ksp.destroy()
        # Rank 0 has no PETSc communicator. The other ranks keep it through the PC.
        PETSc.garbage_cleanup(comm)
        if pc is not None:
            pc.destroy()
        mpicomm.Free()


# --------------------------------------------------------------------

if __name__ == '__main__':
    unittest.main()
