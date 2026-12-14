#!/usr/bin/env python3
"""
S1d Clean Verification: Exact Bohning Monotone-Majorization Closed-Form Convex IRLS
for c=1 W_2-part Cluster Readout Experts on REAL Rare-Token TF-IDF MiniPhy enwik8!
(Fixes diagonal-Newton softmax overshoot via exact Bohning bound H_diag >= 0.5*X^T X
and uses per-row int4 scales matching brainfreeze/BFSGA002.)
"""
import math
import time
import zlib
import numpy as np
from s1_rls_lofi_w2part import load_enwik8_slice, build_byte_features, softmax_ce_chunk


def main():
    t0 = time.time()
    D, V = 48, 256
    # Fit base static readout W0 on [0..1MB] of raw enwik8 (simulating Regime B out-of-slice static model)
    raw_tr = load_enwik8_slice("/home/antigravity/solomon_hybrid/data/enwik8", 0, 1_000_004)
    X_tr, y_tr = build_byte_features(raw_tr, d_feat=D, seed=42)
    W0 = np.zeros((D, V), dtype=np.float32)
    counts = np.bincount(y_tr, minlength=V).astype(np.float32) + 1.0
    b0 = np.log(counts / counts.sum()).astype(np.float32)
    mW = np.zeros_like(W0); vW = np.zeros_like(W0)
    mb = np.zeros_like(b0); vb = np.zeros_like(b0)
    bs = 4096; step = 0
    for ep in range(2):
        for i in range(0, len(X_tr) - bs, bs):
            step += 1
            xb, yb = X_tr[i : i + bs], y_tr[i : i + bs]
            p, _ = softmax_ce_chunk(xb @ W0 + b0, yb)
            p[np.arange(bs), yb] -= 1.0
            gW = (xb.T @ p) / bs + 1e-4 * W0
            gb = p.mean(axis=0)
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            lr = 0.08 * (0.5 ** ep)
            W0 -= lr * (mW / (1 - 0.9**step)) / (np.sqrt(vW / (1 - 0.999**step)) + 1e-6)
            b0 -= lr * (mb / (1 - 0.9**step)) / (np.sqrt(vb / (1 - 0.999**step)) + 1e-6)

    # Evaluate on 2.0 MB of REAL Rare-Token TF-IDF MiniPhy ordered enwik8 (K=8 clusters x 250 KB)
    raw_mp = load_enwik8_slice("/home/antigravity/solomon_hybrid/data/enwik8_miniphy_tfidf.bin", 20_000_000, 2_000_004)
    X, y = build_byte_features(raw_mp, d_feat=D, seed=42)
    K = 8
    cl_size = len(X) // K

    bits_base = 0.0
    bits_fp32 = 0.0
    bits_q4 = 0.0
    q_stream = bytearray()

    for k in range(K):
        xk = X[k * cl_size : (k + 1) * cl_size]
        yk = y[k * cl_size : (k + 1) * cl_size]
        logits0 = xk @ W0 + b0
        _, b0_k = softmax_ce_chunk(logits0, yk)
        bits_base += b0_k

        # Exact Bohning Majorization-Minimization (guaranteed monotone NLL decrease on convex softmax!):
        lam = 40.0
        XtX = (xk.T @ xk).astype(np.float64)
        L_chol = np.linalg.cholesky(0.5 * XtX + lam * np.eye(D))
        dW = np.zeros((D, V), dtype=np.float32)
        db = np.zeros(V, dtype=np.float32)
        for _ in range(2):
            # Process in 32K sub-batches to keep RAM < 100 MB!
            gW = np.zeros((D, V), dtype=np.float64)
            gb = np.zeros(V, dtype=np.float64)
            for s in range(0, cl_size, 32768):
                xs = xk[s : s + 32768]
                ys = yk[s : s + 32768]
                p, _ = softmax_ce_chunk(logits0[s : s + 32768] + xs @ dW + db, ys)
                p[np.arange(len(ys)), ys] -= 1.0
                gW += xs.T @ p
                gb += p.sum(axis=0)
            gW += lam * dW
            gb += lam * db
            # Exact Cholesky solve: (0.5 XtX + lam I)^-1 gW
            z = np.linalg.solve(L_chol, gW)
            step_W = np.linalg.solve(L_chol.T, z).astype(np.float32)
            step_b = (gb / (0.5 * cl_size + lam)).astype(np.float32)
            dW -= step_W
            db -= step_b

        # FP32 check
        b_fp = 0.0
        for s in range(0, cl_size, 32768):
            _, bs_f = softmax_ce_chunk(logits0[s : s + 32768] + xk[s : s + 32768] @ dW + db, yk[s : s + 32768])
            b_fp += bs_f
        bits_fp32 += b_fp

        # Rank-8 truncated SVD + per-row symmetric int4 quantization ([-7..7], matching BFSGA002!)
        U, sv, Vt = np.linalg.svd(dW, full_matrices=False)
        r = 8
        A_r = (U[:, :r] * np.sqrt(sv[:r])).astype(np.float32)       # [D, r]
        B_r = (np.sqrt(sv[:r])[:, None] * Vt[:r, :]).astype(np.float32)  # [r, V]

        def quant4_row(arr):
            sc = np.max(np.abs(arr), axis=-1, keepdims=True) / 7.0 + 1e-8
            q = np.clip(np.round(arr / sc), -7, 7).astype(np.int8)
            return q, sc.astype(np.float16), (q.astype(np.float32) * sc.astype(np.float16).astype(np.float32))

        qA, scA, A_hat = quant4_row(A_r)
        qB, scB, B_hat = quant4_row(B_r)
        qb, scb, b_hat = quant4_row(db[None, :])
        b_hat = b_hat[0]

        # Pack nibbles (2 int4 per byte) + fp16 scales
        for qarr, scarr in [(qA, scA), (qB, scB), (qb, scb)]:
            flat = (qarr.ravel().astype(np.int32) + 8).astype(np.uint8)
            if len(flat) % 2: flat = np.append(flat, np.uint8(8))
            nib = (flat[0::2] << 4) | flat[1::2]
            q_stream.extend(nib.tobytes())
            q_stream.extend(scarr.tobytes())

        dW_hat = A_hat @ B_hat
        b_q = 0.0
        for s in range(0, cl_size, 32768):
            _, bs_q = softmax_ce_chunk(logits0[s : s + 32768] + xk[s : s + 32768] @ dW_hat + b_hat, yk[s : s + 32768])
            b_q += bs_q
        bits_q4 += b_q

    packed = zlib.compress(bytes(q_stream), level=9)
    w2_b = len(packed)
    saved_fp = (bits_base - bits_fp32) / 8.0
    saved_q4 = (bits_base - bits_q4) / 8.0
    eta = saved_q4 / max(w2_b, 1)
    print("=" * 72)
    print(f"SOLOMON-HYBRID S1d (BOHNING CHOLESKY FIX) on 4 MB TF-IDF MiniPhy enwik8 ({time.time()-t0:.1f}s)")
    print("=" * 72)
    print(f"  Base payload:          {bits_base/8/1e6:.4f} MB ({bits_base/len(X):.4f} bpb)")
    print(f"  Adapted (FP32):        {bits_fp32/8/1e6:.4f} MB ({bits_fp32/len(X):.4f} bpb | gross save={saved_fp/1e3:+.2f} KB)")
    print(f"  Adapted (Rank-8 INT4): {bits_q4/8/1e6:.4f} MB ({bits_q4/len(X):.4f} bpb | gross save={saved_q4/1e3:+.2f} KB)")
    print(f"  Packed |W_2-part| c=1: {w2_b/1e3:.2f} KB (zlib-9 upper bound; nibble raw={len(q_stream)/1e3:.1f} KB)")
    print(f"  NET saved (c=1):       {(saved_q4 - w2_b)/1e3:+.2f} KB  |  EMPIRICAL LEVERAGE eta = {eta:.2f}x  (Pass >= 1.35x: {'PASS!' if eta >= 1.35 else 'FAIL'})")


if __name__ == "__main__":
    main()
