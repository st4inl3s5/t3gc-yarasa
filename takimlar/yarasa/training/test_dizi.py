"""Dizi ve azimut kodunun donanımsız testleri.

Çalıştırma: `uv run --with pytest --with numpy python -m pytest training/test_dizi.py`
ya da pytest olmadan: `python3 training/test_dizi.py` (yalnızca numpy gerekir).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dizi import azimut_srp, gecikme_gcc, gecikmeler, mikrofon_konumlari  # noqa: E402
from dizi_benzet import kanallara_yay  # noqa: E402
from okuyucu import mono, oku_wav  # noqa: E402
from ozellik import indir  # noqa: E402

SR = 16000
_GERCEK: np.ndarray | None = None


def _aci_hatasi(tahmin: float, gercek: float) -> float:
    return abs((tahmin - gercek + 180.0) % 360.0 - 180.0)


def _gercek_kayit(sure_sn: float = 1.5) -> np.ndarray:
    """test-seti'ndeki gerçek bir drone klibini 16 kHz mono döndürür."""
    global _GERCEK
    if _GERCEK is None:
        x, sr = oku_wav(_KOK / "test-seti" / "drone-001.wav")
        tam = indir(mono(x), sr, SR)
        hedef = int(round(1.5 * SR))
        _GERCEK = tam[:hedef] if tam.size >= hedef else np.pad(tam, (0, hedef - tam.size))
    hedef = int(round(sure_sn * SR))
    return _GERCEK[:hedef]


def test_gecikme_isareti_ve_alt_ornek():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(SR // 2)
    gecikme = 3.4 / SR
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1.0 / SR)
    y = np.fft.irfft(X * np.exp(-2j * np.pi * f * gecikme), x.size)
    tahmin, tepe = gecikme_gcc(x, y, SR)
    assert abs(tahmin - gecikme) < 0.15 / SR, (tahmin * SR, gecikme * SR)
    assert tepe > 0.5


def test_sifir_azimutta_on_mikrofonlar_erken():
    konumlar = mikrofon_konumlari()
    d = gecikmeler(0.0, konumlar)
    assert d.shape == (4,)
    assert d[0] > 0 and d[1] > 0 and d[2] < 0 and d[3] < 0
    assert np.isclose(d[0], d[1]) and np.isclose(d[2], d[3])


def test_tik_onde_gelme_yonu():
    x = np.zeros(4096)
    x[1000] = 1.0
    y = kanallara_yay(x, SR, 90.0, kazanc_sapmasi_db=0.0)  # 90° = sağ
    tepeler = [int(np.argmax(y[:, i])) for i in range(4)]
    assert tepeler[1] < tepeler[0], tepeler   # ön-sağ, ön-sol'den erken
    assert tepeler[3] < tepeler[2], tepeler   # arka-sağ, arka-sol'den erken


def test_azimut_taramasi_5_derece():
    rng = np.random.default_rng(11)
    x = rng.standard_normal(SR // 2)
    hatalar = []
    for gercek in range(0, 360, 15):
        y = kanallara_yay(x, SR, float(gercek), kazanc_sapmasi_db=0.0)
        tahmin, guven = azimut_srp(y, SR)
        hatalar.append(_aci_hatasi(tahmin, gercek))
        assert guven > 0.3, (gercek, tahmin, guven)
    assert max(hatalar) < 3.0, f"en büyük hata {max(hatalar):.2f}°"


def test_gurultulu_kayitta_cogunluk_dogru():
    rng = np.random.default_rng(19)
    x = rng.standard_normal(SR // 2)
    hatalar = []
    for gercek in range(0, 360, 30):
        y = kanallara_yay(
            x, SR, float(gercek), gurultu_db=0.0, kazanc_sapmasi_db=1.0,
            rng=np.random.default_rng(gercek),
        )
        tahmin, _ = azimut_srp(y, SR)
        hatalar.append(_aci_hatasi(tahmin, gercek))
    assert sum(h < 15.0 for h in hatalar) >= 10, hatalar


def test_iki_kanal_reddedilir():
    try:
        azimut_srp(np.zeros((100, 2)), SR)
    except ValueError:
        return
    raise AssertionError("iki kanalda hata vermeliydi")


def test_dort_kartal_yonu():
    x = _gercek_kayit(1.5)
    for gercek in (0.0, 90.0, 180.0, 270.0):
        y = kanallara_yay(x, SR, gercek, gurultu_db=10.0,
                          kazanc_sapmasi_db=2.0, rng=np.random.default_rng(int(gercek) + 1))
        tahmin, guven = azimut_srp(y, SR)
        assert _aci_hatasi(tahmin, gercek) < 2.0, (gercek, tahmin)
        assert guven > 0.3, (gercek, guven)


def test_izgara_disi_acilar():
    x = _gercek_kayit(1.5)
    for gercek in (17.0, 103.0, 244.0, 317.0):
        y = kanallara_yay(x, SR, gercek, gurultu_db=10.0,
                          kazanc_sapmasi_db=3.0, rng=np.random.default_rng(int(gercek)))
        tahmin, _ = azimut_srp(y, SR)
        assert _aci_hatasi(tahmin, gercek) < 3.0, (gercek, tahmin)


def test_gurultu_ve_kazanc_sapmasi():
    x = _gercek_kayit(1.5)
    hatalar = []
    for gercek in range(0, 360, 30):
        y = kanallara_yay(x, SR, float(gercek), gurultu_db=0.0,
                          kazanc_sapmasi_db=6.0, rng=np.random.default_rng(gercek + 7))
        tahmin, _ = azimut_srp(y, SR)
        hatalar.append(_aci_hatasi(tahmin, float(gercek)))
    assert max(hatalar) < 5.0, hatalar


def test_kisa_pencere():
    x = _gercek_kayit(0.25)
    for gercek in (37.0, 142.0, 263.0):
        y = kanallara_yay(x, SR, gercek, gurultu_db=10.0,
                          kazanc_sapmasi_db=2.0, rng=np.random.default_rng(int(gercek) + 3))
        tahmin, _ = azimut_srp(y, SR)
        assert _aci_hatasi(tahmin, gercek) < 4.0, (gercek, tahmin)


def test_olu_kanal_toleransi():
    x = _gercek_kayit(1.5)
    y = kanallara_yay(x, SR, 123.0, gurultu_db=10.0, kazanc_sapmasi_db=2.0,
                      rng=np.random.default_rng(5))
    y[:, 1] = 0.0
    tahmin, guven = azimut_srp(y, SR)
    assert _aci_hatasi(tahmin, 123.0) < 3.0, tahmin
    assert guven > 0.3, guven


TESTLER = (
    test_gecikme_isareti_ve_alt_ornek,
    test_sifir_azimutta_on_mikrofonlar_erken,
    test_tik_onde_gelme_yonu,
    test_azimut_taramasi_5_derece,
    test_gurultulu_kayitta_cogunluk_dogru,
    test_iki_kanal_reddedilir,
    test_dort_kartal_yonu,
    test_izgara_disi_acilar,
    test_gurultu_ve_kazanc_sapmasi,
    test_kisa_pencere,
    test_olu_kanal_toleransi,
)

if __name__ == "__main__":
    for test in TESTLER:
        test()
        print(f"ok  {test.__name__}")
