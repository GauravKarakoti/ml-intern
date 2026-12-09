"""Applies the claim's falsification rule to the measured numbers (mean, SEM over 3 seeds).
Numbers are copied from summary.csv / summary_grid.csv / summary_same1.csv in
https://huggingface.co/datasets/GauravKarakoti/sgprop-mnist-bandit-table4-repro
Run: python check_claim.py
"""
from math import hypot

# (reward@600, reward@1000, MSE@1000 in 1e-3), each (mean, sem)
BACKPROP = ((0.4264, 0.0172), (0.5496, 0.0197), (398.6, 57.7))
SGPROP = {  # sg_same, 2 SG updates/step, by sg-lr
    "1e-5": ((0.4432, 0.0204), (0.3842, 0.0835), (190.6, 29.0)),
    "3e-5": ((0.4269, 0.0121), (0.5480, 0.0255), (332.8, 63.5)),
    "1e-4": ((0.3617, 0.0080), (0.5214, 0.0140), (521.8, 49.8)),
    "3e-4": ((0.1732, 0.0097), (0.2923, 0.0175), (393.2, 40.4)),
    "1e-3 (paper's setting)": ((0.1175, 0.0004), (0.1365, 0.0019), (76250.2, 5287.8)),
    "1e-3, 1 SG update/step": ((0.1183, 0.0001), (0.1448, 0.0024), (157.9, 11.1)),
}
PAPER = {"sgprop reward@600": 0.474, "sgprop reward@1000": 0.602, "sgprop MSE@1000": 21.0,
         "backprop MSE@1000": 380.0}

print("Paper claims sgprop reward > backprop (beyond combined SEM) and ~18x lower MSE.\n")
print(f"{'setting':26} {'d@600':>8} {'d@1000':>8} {'MSE ratio bp/sg':>16}  verdict")
claim_holds_anywhere = False
for name, (r6, r10, mse) in SGPROP.items():
    d6, c6 = r6[0] - BACKPROP[0][0], hypot(r6[1], BACKPROP[0][1])
    d10, c10 = r10[0] - BACKPROP[1][0], hypot(r10[1], BACKPROP[1][1])
    ratio = BACKPROP[2][0] / mse[0]
    ok = d6 > c6 and d10 > c10 and ratio > 5
    claim_holds_anywhere |= ok
    print(f"{name:26} {d6:+8.3f} {d10:+8.3f} {ratio:16.2f}  {'claim holds' if ok else 'claim NOT met'}")
print(f"\nPaper's backprop MSE {PAPER['backprop MSE@1000']} vs ours {BACKPROP[2][0]} -> baseline reproduces.")
print("FALSIFIED: no setting meets the claim" if not claim_holds_anywhere else "Claim met somewhere")