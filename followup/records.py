"""Verify seven pinned baseline JSON records that Git normalizes to LF.

Raw experiment CSVs, signed code, model weights and run metadata always
retain strict byte hashes. Never use this for general file comparison.
"""
import json

import panel as p


# SHA-256 of the tracked LF blobs. The inference PC had a CRLF checkout
# of the model manifests, data source and two J96 head-selection files.
PIN={
    "results/stage2/g2_locator.json": "548c2cb4fcf7c5f4cf47371819a997ca74c52cc30169bbea1f52a1cde266ed87",
    "results/stage2/q15_locator.json": "0a7f48b43af32981f3af6c64aa56b104ed0efaec083aa2455a3f75029407d5b8",
    "results/g2_model.json": "c98f51b9651e0895051dd48760320ce7806d9bd3212e4949076dc5825f633803",
    "results/q15_model.json": "5eac64c17f9f2837fe6ce397bfea50203dc4ba7dffc52b88e172c531dec52a83",
    "results/k21_model.json": "eb9bbfbf23537fac473b1854dfea7d766e4cafc56f944e5ad076c5bbcd0417a6",
    "results/s17_model.json": "703ed52fdedc80cb8d685c25c4c8df81ff801ef444bc19f82de628b78abc38f6",
    "results/stage2/corrections_source.json": "8d05e713d322cd7b4213a98e2684b974df174c0325376a440c533766b9d76155"
}


def variants(name,raw):
    if name not in PIN:
        raise ValueError("Not an original record")
    lf=raw.replace(b"\r\n",b"\n")
    crlf=lf.replace(b"\n",b"\r\n")
    if raw not in (lf,crlf) or b"\r" in lf or p.sha(lf)!=PIN[name]:
        raise ValueError("Record changed: "+name)
    return {p.sha(lf),p.sha(crlf)}


def verify_record(name,expected):
    raw=(p.ROOT/name).read_bytes()
    if expected not in variants(name,raw):
        raise ValueError("Wrong run digest for "+name)
    return json.loads(raw)


def verify_model(tag,cfg):
    meta=verify_record(f"results/{tag}_model.json",cfg["manifest"])
    if (cfg["tag"],cfg["model"],cfg["revision"])!=(tag,meta["repo"],meta["rev"]):
        raise ValueError("Model identity or revision changed")


def self_test():
    for name in PIN:
        lf=(p.ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        windows=lf.replace(b"\n",b"\r\n")
        for version in (lf,windows):
            assert variants(name,version)=={p.sha(lf),p.sha(windows)}
        invalid=[lf+b" ",lf.replace(b"\n",b"\r\n",1),lf[1:]]
        if name.endswith("_locator.json"):
            item=json.loads(lf)
            n=str(item["recipient"][0]).encode()
            assert n in lf
            invalid.append(lf.replace(n,b"99",1))
        for bad in invalid:
            try:
                variants(name,bad)
            except ValueError:
                continue
            raise AssertionError("Accepted changed content")
        try:
            verify_record(name,p.sha(b""))
        except ValueError:
            continue
        raise AssertionError("Accepted another hash")
    print("Verified seven pinned JSON records in both line endings and rejected mutations")


if __name__=="__main__":
    self_test()
