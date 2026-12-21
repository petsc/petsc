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

    def testVariableScale(self):
        def residual(A, x, f):
            a, b = x.array_r / units
            f.array = [a * a + b, a * b, b * b]

        def checkh(A, x, a, h):
            np.testing.assert_array_equal(x.array_r, u.array_r)
            np.testing.assert_array_equal(a.array_r, v.array_r)

        A = PETSc.Mat().createMFFD((3, 2), comm=PETSc.COMM_SELF)
        A.setMFFDFunction(residual)
        A.setMFFDCheckh(checkh)
        A.setMFFDType(PETSc.Mat.MFFDType.DS)
        delta = 0.125
        A.setMFFDFunctionError(delta)
        u, y = A.createVecs()
        v = u.duplicate()
        eps = np.finfo(PETSc.RealType).eps
        # The final case explicitly nondimensionalizes the variables.
        for units, scale in (([1, 1], [4, 1]), ([3, 10], [12, 10]), ([0.25, 1], None)):
            u.array = np.multiply([2, -1], units)
            v.array = units
            if scale is None:
                A.setMFFDVariableScale(None)
            else:
                s = u.duplicate()
                s.array = scale
                A.setMFFDVariableScale(s)
                s.destroy()
            A.setMFFDBase(u)
            A.mult(v, y)
            h = A.getMFFDH()
            self.assertAlmostEqual(h / delta, -20 / 17, delta=8 * eps)
            np.testing.assert_allclose(
                y.array_r, [5 + h, 1 + h, -2 + h], rtol=0, atol=32 * eps / abs(h)
            )
        A.destroy()
        u.destroy()
        v.destroy()
        y.destroy()

    @unittest.skipIf(np.iscomplexobj(PETSc.ScalarType()), 'requires real scalars')
    def testCentered(self):
        samples = []
        steps = []

        def square(A, x, f):
            samples.append(x.array_r.copy())
            steps.append(A.getMFFDH())
            f.pointwiseMult(x, x)

        A = PETSc.Mat().createMFFD(2, comm=PETSc.COMM_SELF)
        A.setMFFDFunction(square)
        u, y = A.createVecs()
        u.array = [3, 4]
        f = u.duplicate()
        f.pointwiseMult(u, u)
        A.setMFFDBase(u, f)
        v = u.duplicate()
        v.array = [0, -2]
        A.mult(v, y)
        self.assertEqual(len(samples), 1)
        forward = y.array_r.copy()
        A.setMFFDStencil(PETSc.Mat.MFFDStencil.CENTERED)
        A.setMFFDHHistory(1)
        A.mult(v, y)
        h = A.getMFFDH()
        self.assertEqual(len(samples), 3)
        self.assertEqual(steps[1:], [h, h])
        np.testing.assert_array_equal(A.getMFFDHHistory(), [h])
        np.testing.assert_array_equal(samples[1], u.array_r + h * v.array_r)
        np.testing.assert_array_equal(samples[2], u.array_r - h * v.array_r)
        eps = np.finfo(PETSc.RealType).eps
        self.assertAlmostEqual(h, np.cbrt(6 * eps) / 2, delta=5 * eps * h)
        tol = 8 * eps ** (2 / 3)
        np.testing.assert_allclose(y.array_r, [0, -16], rtol=tol, atol=tol)
        v.scale(-1)
        A.mult(v, y)
        np.testing.assert_allclose(y.array_r, [0, 16], rtol=tol, atol=tol)
        np.testing.assert_array_equal(f.array_r, [9, 16])
        v.scale(-1)
        A.setMFFDStencil(None)
        A.mult(v, y)
        self.assertEqual(len(samples), 6)
        np.testing.assert_array_equal(y.array_r, forward)
        A.destroy()
        u.destroy()
        v.destroy()
        f.destroy()
        y.destroy()

    @unittest.skipIf(np.iscomplexobj(PETSc.ScalarType()), 'requires real scalars')
    def testCenteredJump(self):
        def jump(A, x, f):
            f[0] = x[0] + 0.25 * (x[0] > 1)
            f.assemble()

        A = PETSc.Mat().createMFFD(1, comm=PETSc.COMM_SELF)
        A.setMFFDStencil(PETSc.Mat.MFFDStencil.CENTERED)
        A.setMFFDFunction(jump)
        x, y = A.createVecs()
        x.set(0.75)
        A.setMFFDBase(x)
        x.set(1)
        tol = 8 * np.finfo(PETSc.RealType).eps
        for step in (0.125, 0.5):
            A.setMFFDFunctionError(step**1.5 / np.sqrt(1.75))
            A.mult(x, y)
            h = A.getMFFDH()
            self.assertAlmostEqual(h, step, delta=tol * step)
            expected = 1 if step == 0.125 else 1 + 0.25 / (2 * h)
            self.assertAlmostEqual(y[0], expected, delta=tol)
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
