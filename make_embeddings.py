"""
Tache 1 (MM-CTR) : embeddings d'items de dimension 128.

 - 32 dims : contenu texte (BERT 768 -> PCA)
 - 32 dims : contenu image (CLIP 1024 -> PCA)
 - 64 dims : signal collaboratif, appris UNIQUEMENT sur les historiques item_seq de train.parquet
             (co-occurrences d'items dans une fenetre glissante -> PPMI -> SVD tronquee)

Aucune donnee externe, aucun label utilise, modele CTR non touche.
Seule la colonne item_emb_d128 de item_info.parquet est remplacee (ligne 0 = padding conservee).

Usage :
  python make_embeddings.py --data D:\\mmctr\\data\\microlens --out D:\\mmctr\\data\\microlens_cf
"""
import argparse, os, shutil, time
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def one_sequence_per_user(train_path, batch_rows=500_000):
    """Garde, pour chaque user, la sequence la plus longue (evite de compter 6 fois le meme historique)."""
    pf = pq.ParquetFile(train_path)
    log(f"schema train : {[(f.name, str(f.type)) for f in pf.schema_arrow]}")
    seq_candidates = [f.name for f in pf.schema_arrow
                      if pa.types.is_list(f.type) or pa.types.is_large_list(f.type) or pa.types.is_fixed_size_list(f.type)]
    if "hist_seq" in seq_candidates:
        seq_col = "hist_seq"
    elif "item_seq" in seq_candidates:
        seq_col = "item_seq"
    elif len(seq_candidates) == 1:
        seq_col = seq_candidates[0]
    else:
        raise RuntimeError(f"colonne d'historique introuvable parmi {seq_candidates}")
    log(f"colonne d'historique utilisee : {seq_col}")
    uids = np.concatenate([b.column("user_id").to_numpy() for b in pf.iter_batches(batch_size=batch_rows, columns=["user_id"])])
    uniq, inv = np.unique(uids, return_inverse=True)
    n_users = len(uniq)
    log(f"{len(uids)} lignes train, {n_users} utilisateurs")
    best_seq = None
    best_nnz = np.full(n_users, -1, dtype=np.int16)
    pos = 0
    for b in pf.iter_batches(batch_size=batch_rows, columns=[seq_col]):
        col = b.column(seq_col)
        seq = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1).astype(np.int32)
        if best_seq is None:
            best_seq = np.zeros((n_users, seq.shape[1]), dtype=np.int32)
        u = inv[pos:pos + len(seq)]
        pos += len(seq)
        nnz = (seq > 0).sum(1).astype(np.int16)
        order = np.argsort(nnz, kind="stable")          # la plus longue en dernier => elle gagne
        u, seq, nnz = u[order], seq[order], nnz[order]
        keep = nnz > best_nnz[u]
        best_seq[u[keep]] = seq[keep]
        best_nnz[u[keep]] = nnz[keep]
    return best_seq


def cooccurrence(seqs, n_items, window, chunk=100_000):
    C = sp.csr_matrix((n_items, n_items), dtype=np.float32)
    for s in range(0, len(seqs), chunk):
        blk = seqs[s:s + chunk]
        rows, cols = [], []
        for d in range(1, window + 1):
            a, b = blk[:, :-d].ravel(), blk[:, d:].ravel()
            m = (a > 0) & (b > 0) & (a != b)
            rows.append(a[m]); cols.append(b[m])
        r, c = np.concatenate(rows), np.concatenate(cols)
        C = C + sp.coo_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n_items, n_items)).tocsr()
        log(f"  co-occurrence : {min(s + chunk, len(seqs))}/{len(seqs)} utilisateurs")
    return C + C.T


def ppmi_svd(C, dim, min_count, alpha=0.75, seed=0):
    C = C.tocoo()
    keep = C.data >= min_count
    r, c, v = C.row[keep], C.col[keep], C.data[keep]
    total = v.sum()
    row_sum = np.bincount(r, weights=v, minlength=C.shape[0])
    ctx = row_sum ** alpha
    ctx = ctx / ctx.sum()
    pmi = np.log((v / total) / ((row_sum[r] / total) * ctx[c] + 1e-12) + 1e-12)
    pos = pmi > 0
    P = sp.csr_matrix((pmi[pos].astype(np.float32), (r[pos], c[pos])), shape=C.shape)
    log(f"PPMI : {P.nnz} entrees non nulles ; SVD {dim} dims ...")
    U, S, _ = randomized_svd(P, n_components=dim, n_iter=5, random_state=seed)
    return (U * np.sqrt(S)).astype(np.float32)


def content_block(x, dim, seed=0):
    x = StandardScaler().fit_transform(x.astype(np.float32))
    return PCA(n_components=dim, svd_solver="randomized", random_state=seed).fit_transform(x).astype(np.float32)


def unit(z):
    s = z.std()
    return z / s if s > 0 else z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--txt-dim", type=int, default=32)
    ap.add_argument("--img-dim", type=int, default=32)
    ap.add_argument("--cf-dim", type=int, default=64)
    ap.add_argument("--cf-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.txt_dim + a.img_dim + a.cf_dim == 128, "la somme des dimensions doit valoir 128"

    info = pl.read_parquet(os.path.join(a.data, "item_info.parquet"))
    raw = pl.read_parquet(os.path.join(a.data, "item_raw_feature.parquet"), columns=["item_id", "txt_emb_BERT", "img_emb_CLIPRN50"])
    n_items = info.height                                   # 91718 (ligne 0 = padding)
    ids = raw["item_id"].to_numpy()
    assert (ids == info["item_id"].to_numpy()[1:]).all(), "item_id non alignes"

    log("bloc texte"); T = unit(content_block(raw["txt_emb_BERT"].to_numpy(), a.txt_dim, a.seed))
    log("bloc image"); I = unit(content_block(raw["img_emb_CLIPRN50"].to_numpy(), a.img_dim, a.seed))

    log("historiques (train uniquement)")
    seqs = one_sequence_per_user(os.path.join(a.data, "train.parquet"))
    seqs[seqs >= n_items] = 0
    log("co-occurrences")
    C = cooccurrence(seqs, n_items, a.window)
    F = unit(ppmi_svd(C, a.cf_dim, a.min_count, seed=a.seed)) * a.cf_weight   # (n_items, cf_dim), ligne 0 ~ 0

    emb = np.zeros((n_items, 128), dtype=np.float64)
    emb[1:, :a.txt_dim] = T
    emb[1:, a.txt_dim:a.txt_dim + a.img_dim] = I
    emb[:, a.txt_dim + a.img_dim:] = F
    emb[0] = 0.0                                              # padding
    assert np.isfinite(emb).all()
    cold = int((np.abs(F[1:]).sum(1) == 0).sum())
    log(f"items sans signal collaboratif : {cold}/{n_items - 1}")

    os.makedirs(a.out, exist_ok=True)
    new_info = info.with_columns(pl.Series("item_emb_d128", emb, dtype=pl.Array(pl.Float64, 128)))
    new_info.write_parquet(os.path.join(a.out, "item_info.parquet"))
    for f in ["train.parquet", "valid.parquet", "test_unlabeled.parquet", "item_raw_feature.parquet"]:
        dst = os.path.join(a.out, f)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(a.data, f), dst)
    log(f"ecrit : {os.path.join(a.out, 'item_info.parquet')}  shape={emb.shape}")


if __name__ == "__main__":
    main()