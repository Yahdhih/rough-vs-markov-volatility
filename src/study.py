from run import *
mode = sys.argv[1]
if mode in TRUE:                      # one truth model per process
    E, G_ = Engine(2**14, 12, 14, 0), Engine(2**16, 12, 14, 77); tgt = G_.smile(mode, TRUE[mode]); V = Engine(2**16, 12, 14, 5); out = []
    for nm in TRUE:
        p, _, n = calibrate(E, nm, tgt); fit = V.smile(nm, p); e = (fit - tgt) * 100
        # extrapolation: calibrate without the two shortest maturities, predict them
        class W:                     # same engine, error masked on the held-out maturities
            smile = staticmethod(lambda a, b: np.where(np.arange(7)[:, None] < 2, tgt, E.smile(a, b)))
        q, _, _ = calibrate(W, nm, tgt); x = (V.smile(nm, q) - tgt)[:2] * 100
        out.append(dict(truth=mode, model=nm, npar=len(p), p=list(p), rmse=float(np.sqrt((e**2).mean())), maxerr=float(np.abs(e).max()), extra=float(np.sqrt((x**2).mean())), evals=n, fit=fit.tolist(), target=tgt.tolist())); o = out[-1]; print(mode, "->", nm, np.round(p, 3), "rmse", round(o["rmse"], 3), "max", round(o["maxerr"], 2), "extrap", round(o["extra"], 3), n, flush=True)
    dump(out, f"../results/{mode}.json")
