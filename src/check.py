from run import *
E = Engine(2**16); print("steps", E.n)
C = E.prices("one", [1e-3, -.7, 1.]); print("eta->0 gives 20% flat vol, max error (vol pts)", np.abs(ivol(C) - .2).max() * 100)
for nm in TRUE:
    a = E.smile(nm, TRUE[nm]); fine = [Engine(2**16, 64, 80, s).smile(nm, TRUE[nm]) for s in (1, 2)]; b = [Engine(2**16, 16, 20, s).smile(nm, TRUE[nm]) for s in (1, 2)]
    print(nm, "1w", np.round(a[0] * 100, 1), "1y", np.round(a[5] * 100, 1), "| MC noise", round(np.sqrt(((b[0] - b[1])**2).mean() / 2) * 100, 3), "| grid error rms/max", round(np.sqrt(((np.mean(b, 0) - np.mean(fine, 0))**2).mean()) * 100, 3), round(np.abs(np.mean(b, 0) - np.mean(fine, 0)).max() * 100, 3))
t = timed(lambda: E.prices("rough", TRUE["rough"]), 7); print("one surface", t)
