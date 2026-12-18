# Sentetik dizi azimut ölçümleri — 18 Aralık 2026

Bu ölçümler `src/dizi.py` içindeki `azimut_srp` hattının **sentetik** sınamasıdır;
gerçek dört mikrofonlu dizi ölçümü değildir. Fiziksel dizi ve kalibrasyon henüz
yok; bu belge kart ve modül olmadan yazılım tarafında nelerin doğrulandığını
ve nelerin doğrulanmadığını kayda geçirir.

## Yöntem

- Kaynak: `test-seti/` içindeki gerçek tek kanal kayıtlar (eşit aralıklarla
  seçilmiş 8 dosya: drone, helikopter ve arka-plan).
- Her kayıt, `training/dizi_benzet.py` ile bilinen bir azimuta ve 180 mm kare
  dizi geometrisine göre dört kanallı sentetik kayda yayıldı. Gecikmeler frekans
  alanında kesirli olarak uygulanır.
- Kanallara bağımsız gürültü ve rastgele kazanç sapması (`±dB`) eklendi.
- Kestirim: `src/dizi.py` → altı çift için GCC-PHAT (0.5–4 kHz), 5° ızgarada
  SRP-PHAT ve parabolik alt-örnek tepe düzeltmesi.
- Ölçüm aracı: `training/azimut_olc.py`; ham JSON çıktıları `wip/` altında.

## Sonuçlar

Her satır tüm açılarda tek bir koşudur; hata gerçek azimut ile kestirim
arasındaki en kısa yay farkıdır.

| Koşu | Pencere | Gürültü | Kazanç sapması | n | MAE | Medyan | p95 | Maks | ≤5° | Güven |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A — 15° ızgara | 1.5 s | 10 dB | ±2 dB | 192 | 0.168° | 0.169° | 0.369° | 0.557° | %100 | 0.670 |
| B — gürültüsüz | 1.5 s | yok | ±2 dB | 192 | 0.144° | 0.187° | 0.249° | 0.250° | %100 | 0.673 |
| C — zor koşul | 1.5 s | 0 dB | ±6 dB | 192 | 0.395° | 0.270° | 1.131° | 2.895° | %100 | 0.605 |
| D — ızgara dışı 12 açı | 1.5 s | 10 dB | ±3 dB | 96 | 0.270° | 0.213° | 0.709° | 1.037° | %100 | 0.675 |
| E — kısa pencere | 0.25 s | 10 dB | ±2 dB | 96 | 0.280° | 0.209° | 0.674° | 3.035° | %100 | 0.664 |
| F — kart hızı | 1.5 s / 15789 Hz | 10 dB | ±2 dB | 192 | 0.094° | 0.072° | 0.251° | 0.525° | %100 | 0.670 |

D koşusundaki açılar: 7, 19, 41, 63, 88, 127, 151, 173, 209, 233, 287, 331°.
F koşusu, kartın ölçülen 15.789 kHz örnekleme oranıyla yeniden örneklenmiş
kayıtlarda yapıldı.

## Sınırlar

- Sentetik yayılımda yansıma, çok yollu sönümlenme, rüzgâr, gövde gölgelemesi,
  mikrofon faz/frekans yanıtı farkı ve gerçek saat kayması yoktur. Bu ölçümler
  gerçek dizinin doğruluğunu kanıtlamaz.
- 3 kanala düşen düzeneklerde (bir mikrofon tamamen yok) 360° kestirim güvenilir
  değil; dört kanallı kare dizi hedeflenir. Tek kanalın sıfır olması (arızalı
  kanal) dört kanal yapısında tolere ediliyor.
- Sabit ve çok dar bantlı saf ton sinyalleri TDOA için dejenere olabilir:
  `training/sentetik_uret.py` içindeki sabit harmonikli drone sinyaliyle
  kestirim 6.7°'ye kadar sapabiliyor ve güven 0.25–0.32'ye düşüyor. Gerçek
  test kayıtları ve geniş bant gürültü içeren karışımlarda bu sapma görülmedi.
- `test-seti/` sınıflandırma için tutulmuş gerçek kayıtlardır; buradaki kullanım
  yalnızca azimut kodunun sentetik sınamasıdır, sınıflandırma sonucuna girmez.

## Sıradaki adımlar

1. Dört kanal overlay'ini (`kurulum/k3-am67a-t3-gem-o1-yarasa-inmp441-dort.dtso`)
   kartta kurup `kurulum/dort-kanal-test.py` ile kanal sırasını ve senkronu doğrulamak.
2. Dört modül gelince bilinen açılarda hoparlör/kaynak ile gerçek dizi MAE'sini
   ölçmek; bu belgedeki sentetik sayılarla karşılaştırmak.
3. Gerçek ölçümlerden sonra gerekirse güven eşiği, çoklu pencere yumuşatma ve
   kanal düzeltmesi eklemek.

## Yeniden üretim

```bash
cd takimlar/yarasa
PYTHONPATH=src python3 training/azimut_olc.py \
  --kaynak test-seti --adim 15 --sure 1.5 --gurultu-db 10 \
  --kazanc-sapmasi-db 2 --en-fazla 8 --cikti ../../wip/azimut-sentetik-A.json
```

Birim testleri: `PYTHONPATH=src python3 -m pytest training/test_dizi.py`.
