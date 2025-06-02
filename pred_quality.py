import numpy as np

def spc_control_chart(data, n_sigma=3):
    """Statistical process control chart with out-of-control detection."""
    x = np.array(data)
    mu = np.mean(x); sig = np.std(x, ddof=1)
    ucl = mu + n_sigma * sig; lcl = mu - n_sigma * sig
    ooc = [(i, round(v, 3)) for i, v in enumerate(x) if v > ucl or v < lcl]
    runs = 0; above = 0
    for v in x:
        if v > mu: above += 1
        else: above = 0
        if above >= 7: runs += 1
    return {"mean": round(mu, 3), "std": round(sig, 3), "ucl": round(ucl, 3), "lcl": round(lcl, 3),
            "out_of_control": ooc, "run_violations": runs, "cpk": round(min(ucl - mu, mu - lcl) / (3*sig), 2) if sig > 0 else 0}

def process_capability(data, usl, lsl):
    """Process capability analysis (Cp, Cpk)."""
    mu = np.mean(data); sig = np.std(data, ddof=1)
    cp = (usl - lsl) / (6 * sig) if sig > 0 else 0
    cpu = (usl - mu) / (3 * sig) if sig > 0 else 0
    cpl = (mu - lsl) / (3 * sig) if sig > 0 else 0
    cpk = min(cpu, cpl)
    capable = cpk >= 1.33
    return {"cp": round(cp, 3), "cpk": round(cpk, 3), "capable": capable, "ppm_defects": round((1 - np.mean((np.array(data) >= lsl) & (np.array(data) <= usl))) * 1e6, 0)}

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    data = rng.normal(50, 2, 100).tolist()
    spc = spc_control_chart(data)
    print(f"SPC: mean={spc['mean']}, UCL={spc['ucl']}, LCL={spc['lcl']}, OOC={len(spc['out_of_control'])}")

    cap = process_capability(data, 56, 44)
    print(f"Capability: Cp={cap['cp']}, Cpk={cap['cpk']}, Capable={cap['capable']}, PPM={cap['ppm_defects']}")
