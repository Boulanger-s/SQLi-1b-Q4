#!/usr/bin/env python3
"""Inspecteur GGUF stdlib : métadonnées, tenseurs, paramètres, octets réels.

Aucune dépendance. Sert à calibrer les estimations Q4/Q5/Q6 sur le fichier
réel plutôt que sur un bits/poids générique.
Usage : python3 gguf_inspect.py modele.gguf [--json]
"""
from __future__ import annotations
import argparse, collections, json, struct, sys
from pathlib import Path

# types GGML : id -> (nom, taille bloc éléments, octets par bloc)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}
META_TYPES = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
              4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
              10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"lecture {n} octets, reçu {len(b)}")
        return b

    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def meta_value(self, t):
        if t == 8:
            return self.string()
        if t == 9:  # array
            et, n = self.u32(), self.u64()
            vals = [self.meta_value(et) for _ in range(n)]
            return vals if n <= 8 else f"<array {n} éléments type {et}>"
        fmt, size = META_TYPES[t]
        return struct.unpack(fmt, self.read(size))[0]


def tensor_bytes(n_elems: int, type_id: int) -> int:
    _, block, nbytes = GGML_TYPES[type_id]
    return (n_elems // block) * nbytes if n_elems % block == 0 else -1


def inspect(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as fh:
        r = Reader(fh)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"magic invalide : {magic!r}")
        version, n_tensors, n_meta = r.u32(), r.u64(), r.u64()
        meta = {}
        for _ in range(n_meta):
            key = r.string()
            meta[key] = r.meta_value(r.u32())
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.u64() for _ in range(r.u32())]
            type_id, offset = r.u32(), r.u64()
            n = 1
            for d in dims:
                n *= d
            tensors.append({"name": name, "dims": dims, "type_id": type_id,
                            "type": GGML_TYPES.get(type_id, (f"?{type_id}",))[0],
                            "params": n, "offset": offset,
                            "bytes": tensor_bytes(n, type_id)})
        header_end = fh.tell()
    alignment = int(meta.get("general.alignment", 32))
    data_start = (header_end + alignment - 1) // alignment * alignment
    by_type = collections.Counter()
    params_by_type = collections.Counter()
    for t in tensors:
        by_type[t["type"]] += max(t["bytes"], 0)
        params_by_type[t["type"]] += t["params"]
    total_params = sum(t["params"] for t in tensors)
    embed = [t for t in tensors if "token_embd" in t["name"] or t["name"].startswith("output")]
    return {
        "file": str(path), "file_bytes": size, "version": version,
        "n_tensors": n_tensors, "header_bytes": header_end,
        "data_start": data_start, "total_params": total_params,
        "bpw_file": round(size * 8 / total_params, 3),
        "bytes_by_type": dict(by_type), "params_by_type": dict(params_by_type),
        "embedding_output_tensors": [
            {k: t[k] for k in ("name", "dims", "type", "params", "bytes")} for t in embed],
        "metadata": {k: v for k, v in meta.items()
                     if not k.startswith("tokenizer.ggml.tokens")
                     and not k.startswith("tokenizer.ggml.merges")},
        "tensors": tensors,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--tensors", action="store_true", help="inclure la liste complète")
    a = ap.parse_args()
    info = inspect(Path(a.gguf))
    if not a.tensors:
        info.pop("tensors")
    if a.json:
        print(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"{info['file']} : {info['file_bytes']:,} octets "
              f"({info['file_bytes']/1e9:.3f} Go), {info['total_params']:,} params, "
              f"{info['bpw_file']} bits/poids fichier")
        for t, b in sorted(info["bytes_by_type"].items(), key=lambda x: -x[1]):
            print(f"  {t:8s} {b:>13,} octets  {info['params_by_type'][t]:>13,} params")
        for t in info["embedding_output_tensors"]:
            print(f"  emb/out {t['name']} {t['dims']} {t['type']} {t['bytes']:,} octets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
