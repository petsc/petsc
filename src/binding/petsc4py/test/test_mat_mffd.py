from petsc4py import PETSc
import numpy as np
import unittest
import weakref
from sys import getrefcount


def identity(A, x, f):
    x.copy(f)


class TestMatMFFD(unittest.TestCase):
    def testFunction(self):
        def function(A, x, f, calls, scale):
            calls.append(A.getType())
            x.copy(f)
            f.scale(scale)

        def functioni(A, i, x, calls, scale):
            calls.append(i)
            return scale * x[i]

        def functionibase(A, x, calls, scale):
            calls.append('base')

        comm = PETSc.COMM_WORLD
        A = PETSc.Mat().createMFFD(2 * comm.size, comm=comm)
        x, y = A.createVecs()
        x.set(0)
        A.setMFFDBase(x)
        calls = []
        callbacks = function, functioni, functionibase
        refs = [getrefcount(cb) for cb in callbacks]
        A.setMFFDFunction(*callbacks, args=(calls,), kargs={'scale': 2})
        A.getDiagonal(y)
        np.testing.assert_allclose(y.array_r, 2)
        self.assertEqual(
            calls, [PETSc.Mat.Type.MFFD, 'base', *range(*x.getOwnershipRange())]
        )
        A.setMFFDFunction(None)
        self.assertEqual([getrefcount(cb) for cb in callbacks], refs)
        A.setMFFDFunction(*callbacks, args=(calls,), kargs={'scale': 2})
        A.setMFFDFunction(identity)
        self.assertEqual([getrefcount(cb) for cb in callbacks], refs)
        x.set(1)
        A.mult(x, y)
        np.testing.assert_allclose(y.array_r, 1)
        A.destroy()
        x.destroy()
        y.destroy()

    def testHistory(self):
        def checkh(A, u, a, h, factor):
            return factor * h

        A = PETSc.Mat().createMFFD(1, comm=PETSc.COMM_SELF)
        A.setMFFDFunction(identity)
        A.setMFFDType(PETSc.Mat.MFFDType.DS)
        A.setMFFDDSUtypical(2)
        A.setMFFDFunctionError(0.125)
        A.setMFFDPeriod(2)
        x, y = A.createVecs()
        x.set(0)
        f = x.copy()
        A.setMFFDBase(x, f)
        f.destroy()
        A.setMFFDHHistory(2)
        A.setMFFDCheckh(checkh, args=(2,))
        x.set(1)
        A.mult(x, y)
        self.assertEqual(A.getMFFDH(), 0.5)
        A.setMFFDCheckh(None)
        x.set(2)
        A.mult(x, y)
        A.mult(x, y)
        self.assertEqual(A.getMFFDH(), 0.125)
        history = A.getMFFDHHistory()
        np.testing.assert_array_equal(history, [0.5, 0.5])
        A.resetMFFDHHistory()
        self.assertEqual(A.getMFFDHHistory().size, 0)
        A.setMFFDType(PETSc.Mat.MFFDType.WP)
        A.setMFFDWPComputeNormU(True)
        A.mult(x, y)
        np.testing.assert_array_equal(A.getMFFDHHistory(), [0.0625])
        np.testing.assert_array_equal(history, [0.5, 0.5])
        storage = weakref.ref(A.getAttr('__mffd_history__'))
        A.setMFFDHHistory(0)
        self.assertIsNone(storage())
        A.mult(x, y)
        self.assertEqual(A.getMFFDHHistory().size, 0)
        A.destroy()
        x.destroy()
        y.destroy()

    def testSNES(self):
        snes = PETSc.SNES().create(PETSc.COMM_SELF)
        x = PETSc.Vec().createSeq(1)
        f = x.duplicate()
        x.set(0)
        snes.setFunction(identity, f)
        snes.setSolution(x)
        snes.setUseMF(True)
        A = snes.getJacobian()[0]
        A.setMFFDFunctionError(0.125)
        A.setMFFDFunction(identity, lambda A, i, x: x[i])
        A.setMFFDHHistory()
        A.destroy()
        A = snes.getJacobian()[0]
        A.assemble()
        A.getDiagonal(f)
        np.testing.assert_allclose(f.array_r, 1)
        A.mult(f, x)
        np.testing.assert_allclose(x.array_r, 1)
        np.testing.assert_array_equal(A.getMFFDHHistory(), [0.125])
        A.setMFFDOptionsPrefix('test_mffd_')
        opts = PETSc.Options('test_mffd_')
        opts['mat_mffd_err'] = 0.25
        opts['mat_mffd_type'] = 'ds'
        opts['mat_mffd_utypical'] = 2
        try:
            A.setFromOptions()
        finally:
            del opts['mat_mffd_err']
            del opts['mat_mffd_type']
            del opts['mat_mffd_utypical']
        A.mult(f, x)
        self.assertEqual(A.getMFFDH(), 0.5)
        A.destroy()
        snes.destroy()
        x.destroy()
        f.destroy()


if __name__ == '__main__':
    unittest.main()
