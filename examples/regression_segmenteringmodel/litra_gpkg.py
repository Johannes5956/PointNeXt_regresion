"""gpkg med de litra, modellen bruger, og deres split (train/val/test) til QGIS.

NY fil (Claude 10/12, Johannes' ønske). Ligger i forken, så det køres herfra (afløser
SPLM3_projekt/src/kontrol/k09_litra_gpkg.py).

Læser (ændres ikke):
    data/lidar/lidarraa/labels.csv          de eksporterede litra og deres låste split (laves af SPLM3's s10)
    cfgs/reg_seg/default.yaml             max_hoejde_afvig og max_punkter, så udvalget er PRÆCIS det samme
                                            som i dataset/forest/forest.py (anden yaml: --cfg)
    <SPLM3_projekt>/02data/dataset_raa/labels.gpkg   polygonerne (EPSG:25832). Stien kan ændres med
                                            miljøvariablen SPLM3_PROJEKT.
    log/reg_seg/**/<run>.csv              (valgfri) sand og forudsagt vedmasse pr. test-litra, som
                                            examples/regression/main.py skriver efter træning. Den nyeste
                                            bruges, eller en bestemt fil med --pred.

Skriver:
    data/lidar/lidarraa/pointnext_litra.gpkg   lag "litra": én polygon pr. brugt litra med kolonnerne
        bevoksning_id, kommune, plantage, litra, split, vedmasse_m3ha, areal_ha, hoejde_tabel_m,
        lidar_max_m, afvig_max_m, n_punkter
        og, hvis der findes forudsigelser: forudsagt_m3ha, fejl_m3ha (forudsagt - sand), abs_fejl_m3ha
        (kun test-litra; main.py gemmer ikke train/val).
    I QGIS: Egenskaber -> Symbologi -> Kategoriseret -> kolonne "split".

Kør fra forkens rod:
    python examples/regression_segmenteringmodel/litra_gpkg.py
    python examples/regression_segmenteringmodel/litra_gpkg.py --pred log/reg_seg/<kørsel>/<kørsel>.csv
"""
import argparse
import os
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml

ROD = Path(__file__).resolve().parents[2]          # forkens rod
SPLM3 = Path(os.environ.get("SPLM3_PROJEKT", r"C:/project/SPLM3/kode/main/SPLM3_projekt"))
POLYGONER = SPLM3 / "02data" / "dataset_raa" / "labels.gpkg"


def udvalg(lab, cfg):
    """Samme filtre som ForestRegression i dataset/forest/forest.py, med værdierne fra yaml'en."""
    common = yaml.safe_load(open(cfg, encoding="utf-8"))["dataset"]["common"]
    data_root = ROD / common.get("data_root", "data/lidar/lidarraa")
    afvig, punkter = common.get("max_hoejde_afvig"), common.get("max_punkter")
    if afvig is not None:
        lab = lab[~(lab["afvig_max_m"].abs() >= afvig)]
    if punkter is not None:
        lab = lab[lab["n_punkter"] <= punkter]
    print(f"Filtre fra {cfg}: max_hoejde_afvig={afvig}, max_punkter={punkter}")
    return lab, data_root


def forudsigelser(sti):
    """Sand og forudsagt vedmasse fra main.py's csv (nyeste, hvis ingen sti gives). None hvis ingen."""
    filer = [Path(sti)] if sti else sorted((ROD / "log" / "reg_seg").glob("**/*.csv"),
                                           key=lambda p: p.stat().st_mtime, reverse=True)
    for f in filer:
        d = pd.read_csv(f)
        if "forudsagt_vedmasse_m3ha" in d.columns:
            print(f"Forudsigelser fra {f}")
            return d[["bevoksning_id", "forudsagt_vedmasse_m3ha"]].rename(
                columns={"forudsagt_vedmasse_m3ha": "forudsagt_m3ha"})
    print("Ingen forudsigelser fundet (kør træningen først); gpkg laves uden.")
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default=str(ROD / "cfgs" / "reg_seg" / "default.yaml"))
    p.add_argument("--pred", default=None, help="csv fra main.py (standard: nyeste i log/reg_seg)")
    args = p.parse_args()

    data_root = ROD / "data" / "lidar" / "lidarraa"
    lab, data_root = udvalg(pd.read_csv(data_root / "labels.csv"), args.cfg)
    geo = gpd.read_file(POLYGONER, layer="labels")[["bevoksning_id", "plantage", "litra", "areal_ha", "geometry"]]
    d = geo.merge(lab, on="bevoksning_id", how="inner")
    mangler = set(lab["bevoksning_id"]) - set(d["bevoksning_id"])
    if mangler:
        print(f"ADVARSEL: {len(mangler)} litra uden polygon: {sorted(mangler)[:5]} ...")

    pred = forudsigelser(args.pred)
    if pred is not None:
        d = d.merge(pred, on="bevoksning_id", how="left")
        d["fejl_m3ha"] = d["forudsagt_m3ha"] - d["vedmasse_m3ha"]
        d["abs_fejl_m3ha"] = d["fejl_m3ha"].abs()

    kolonner = ["bevoksning_id", "kommune", "plantage", "litra", "split", "vedmasse_m3ha", "areal_ha",
                "hoejde_tabel_m", "lidar_max_m", "afvig_max_m", "n_punkter",
                "forudsagt_m3ha", "fejl_m3ha", "abs_fejl_m3ha"]
    d = d[[k for k in kolonner if k in d.columns] + ["geometry"]].sort_values(["split", "bevoksning_id"])

    ud = data_root / "pointnext_litra.gpkg"
    d.to_file(ud, layer="litra", driver="GPKG")
    print(f"Skrev {len(d)} litra til {ud}")
    print(d.groupby(["split", "kommune"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
