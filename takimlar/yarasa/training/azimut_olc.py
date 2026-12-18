"""Dört kanallı dizi için sentetik azimut ölçümü (kart gerekmez).

Gerçek tek kanal kayıtlardan, bilinen azimutlara göre dört kanallı sentetik
karışımlar üretir; `src/dizi.py` içindeki `azimut_srp` çıktısını bu gerçek
açılarla karşılaştırır. Sonuçlar gerçek dizi kalibrasyonunun yerine geçmez;
yalnızca yazılım hattının sentetik sınamasıdır.

    PYTHONPATH=src python3 training/azimut_olc.py \
        --kaynak test-seti --adim 15 --sure 1.5 --gurultu-db 10 \
        --kazanc-sapmasi-db 2 --cikti ../../wip/azimut-sentetik.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dizi import azimut_srp  # noqa: E402
from dizi_benzet import kanallara_yay  # noqa: E402
from okuyucu import mono, oku_wav  # noqa: E402
from ozellik import indir  # noqa: E402

SR = 16000


def _aci_hatasi(tahmin: float, gercek: float) -> float:
    return abs((tahmin - gercek + 180.0) % 360.0 - 180.0)


def _kaynaklari_bul(yollar: list[Path], en_fazla: int) -> list[Path]:
    dosyalar: list[Path] = []
    for yol in yollar:
        if yol.is_dir():
            dosyalar.extend(sorted(yol.glob("*.wav")))
        elif yol.is_file():
            dosyalar.append(yol)
        else:
            raise SystemExit(f"kaynak bulunamadi: {yol}")
    if not dosyalar:
        raise SystemExit("kaynak WAV dosyasi yok")
    if en_fazla > 0 and len(dosyalar) > en_fazla:
        indeksler = np.linspace(0, len(dosyalar) - 1, en_fazla).round().astype(int)
        dosyalar = [dosyalar[int(i)] for i in sorted(set(indeksler.tolist()))]
    return dosyalar


def _kayit_yukle(yol: Path, sure_sn: float, sr: int) -> np.ndarray:
    x, kaynak_sr = oku_wav(yol)
    x = indir(mono(x), kaynak_sr, sr)
    hedef = int(round(sure_sn * sr))
    if x.size >= hedef:
        basla = (x.size - hedef) // 2
        return x[basla:basla + hedef]
    return np.pad(x, (0, hedef - x.size))


def _acilari_uret(metin: str | None, adim: float) -> np.ndarray:
    if metin:
        acilar = [float(parca) for parca in metin.split(",") if parca.strip()]
        if not acilar:
            raise SystemExit("acilar bos")
        return np.asarray(acilar, dtype=np.float64)
    if not adim > 0:
        raise SystemExit("adim sifirdan buyuk olmali")
    return np.arange(0.0, 360.0, adim, dtype=np.float64)


def _ozet(hatalar: list[float], guvenler: list[float], sureler: list[float]) -> dict:
    h = np.asarray(hatalar, dtype=np.float64)
    g = np.asarray(guvenler, dtype=np.float64)
    return {
        "ornek": int(h.size),
        "mae_derece": round(float(h.mean()), 3),
        "medyan_derece": round(float(np.median(h)), 3),
        "p95_derece": round(float(np.percentile(h, 95)), 3),
        "maks_derece": round(float(h.max()), 3),
        "yuzde_5_icinde": round(float((h <= 5.0).mean()), 3),
        "yuzde_15_icinde": round(float((h <= 15.0).mean()), 3),
        "yuzde_30_icinde": round(float((h <= 30.0).mean()), 3),
        "ortalama_guven": round(float(g.mean()), 3),
        "ms_aci": round(float(np.mean(sureler)), 2),
    }


def _satir_yaz(ad: str, ozet: dict, girinti: str = "") -> None:
    print(
        f"{girinti}{ad}: n={ozet['ornek']} MAE={ozet['mae_derece']:.3f}° "
        f"medyan={ozet['medyan_derece']:.3f}° p95={ozet['p95_derece']:.3f}° "
        f"maks={ozet['maks_derece']:.3f}° "
        f"≤5°={100 * ozet['yuzde_5_icinde']:.1f}% "
        f"≤15°={100 * ozet['yuzde_15_icinde']:.1f}% "
        f"güven={ozet['ortalama_guven']:.3f} "
        f"{ozet['ms_aci']:.1f} ms/açı"
    )


def main() -> int:
    ayristirici = argparse.ArgumentParser(
        description="sentetik dört kanallı dizi azimut ölçümü")
    ayristirici.add_argument("--kaynak", type=Path, nargs="+",
                             default=[_KOK / "test-seti"],
                             help="mono WAV dosyası ya da klasörü (varsayılan: test-seti)")
    ayristirici.add_argument("--en-fazla", type=int, default=8,
                             help="en fazla kaç kaynak dosya; 0 = hepsi (varsayılan 8)")
    ayristirici.add_argument("--acilar", default=None,
                             help="virgülle ayrılmış açılar (derece); verilmezse 0..360")
    ayristirici.add_argument("--adim", type=float, default=15.0,
                             help="açı ızgarası adımı (derece; varsayılan 15)")
    ayristirici.add_argument("--sure", type=float, default=1.5,
                             help="pencere süresi (sn; varsayılan 1.5)")
    ayristirici.add_argument("--sr", type=int, default=SR)
    ayristirici.add_argument("--gurultu-db", type=float, default=None,
                             help="kanal başına bağımsız gürültü SNR'ı (dB); yoksa gürültüsüz")
    ayristirici.add_argument("--kazanc-sapmasi-db", type=float, default=2.0,
                             help="kanal kazancı sapması sınırı (±dB; varsayılan 2)")
    ayristirici.add_argument("--tohum", type=int, default=1)
    ayristirici.add_argument("--cikti", type=Path, default=None,
                             help="sonuçları JSON olarak yaz")
    ayarlar = ayristirici.parse_args()

    dosyalar = _kaynaklari_bul(list(ayarlar.kaynak), ayarlar.en_fazla)
    acilar = _acilari_uret(ayarlar.acilar, ayarlar.adim)
    tum_hatalar: list[float] = []
    tum_guvenler: list[float] = []
    tum_sureler: list[float] = []
    kaynak_sonuclari = []

    print(
        f"{len(dosyalar)} kaynak · {len(acilar)} açı · {ayarlar.sure:g} sn · "
        f"sr={ayarlar.sr} · gürültü={ayarlar.gurultu_db} dB · "
        f"kazanç sapması=±{ayarlar.kazanc_sapmasi_db:g} dB"
    )
    for dosya_indeksi, dosya in enumerate(dosyalar):
        x = _kayit_yukle(dosya, ayarlar.sure, ayarlar.sr)
        hatalar: list[float] = []
        guvenler: list[float] = []
        sureler: list[float] = []
        for aci_indeksi, aci in enumerate(acilar):
            tohum = ayarlar.tohum + 1000 * dosya_indeksi + aci_indeksi
            kanallar = kanallara_yay(
                x, ayarlar.sr, float(aci),
                gurultu_db=ayarlar.gurultu_db,
                kazanc_sapmasi_db=ayarlar.kazanc_sapmasi_db,
                rng=np.random.default_rng(tohum),
            )
            basla = time.perf_counter()
            tahmin, guven = azimut_srp(kanallar, ayarlar.sr)
            sureler.append(1000.0 * (time.perf_counter() - basla))
            hatalar.append(_aci_hatasi(tahmin, float(aci)))
            guvenler.append(float(guven))
        ozet = _ozet(hatalar, guvenler, sureler)
        kaynak_sonuclari.append({"dosya": dosya.name, "ozet": ozet,
                                 "hatalar": [round(h, 3) for h in hatalar]})
        _satir_yaz(dosya.name, ozet, "  ")
        tum_hatalar.extend(hatalar)
        tum_guvenler.extend(guvenler)
        tum_sureler.extend(sureler)

    genel = _ozet(tum_hatalar, tum_guvenler, tum_sureler)
    print("genel:")
    _satir_yaz("tümü", genel, "  ")
    if ayarlar.cikti is not None:
        ayarlar.cikti.parent.mkdir(parents=True, exist_ok=True)
        veri = {
            "ayarlar": {
                "kaynaklar": [str(yol) for yol in dosyalar],
                "acilar": [float(a) for a in acilar],
                "sure_sn": ayarlar.sure,
                "sr": ayarlar.sr,
                "gurultu_db": ayarlar.gurultu_db,
                "kazanc_sapmasi_db": ayarlar.kazanc_sapmasi_db,
                "tohum": ayarlar.tohum,
                "not": "sentetik dizi; gerçek mikrofon kalibrasyonu değildir",
            },
            "ozet": genel,
            "kaynaklar": kaynak_sonuclari,
        }
        ayarlar.cikti.write_text(
            json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"yazıldı: {ayarlar.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
