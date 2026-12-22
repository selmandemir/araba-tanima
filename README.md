# Fotoğraftan araba markası, modeli ve yılı tanıma

Yapay Zeka dersi projesi. Lojistik regresyon ile derin öğrenmeyi (ResNet-50) karşılaştırır. İlk aşamada 196 sınıflı Stanford Cars, ikinci aşamada Stanford Cars ile DVM-CAR birlikte kullanılır (510 araba modeli).

Çalıştırma sırası (`.venv\Scripts\python` ile):

1. `ozellik_cikar.py` : fotoğraflardan özellikleri çıkarır
2. `kfold.py hogrenk` ve `kfold.py resnet` : 5 katlı çapraz doğrulama
3. `resnet_egit.py 15` : ResNet-50'yi eğitir
4. `resnet_egit.py 15 2 3 4 5` ve `kfold_ozet.py` : ResNet için kalan 4 tur, bütün turların ortalaması
5. `test_et.py` : test sonuçları, precision, recall, F1
6. `grafik.py` : grafikler
7. `tani.py foto.jpg` : tek fotoğrafta deneme

`veri_hazirla.py` indirilen veriyi JPG ve CSV'ye çevirir (`polars` ister). Fotoğraflar boyutları nedeniyle depoda yoktur; eğitilmiş model `modeller` klasöründedir. Hazır modelle deneme için `NASIL_CALISTIRILIR.txt` dosyasına bakınız.

## Birleşik set (Stanford Cars + DVM-CAR)

1. `birlesik/indir.py` : DVM-CAR'ı indirir (1,1 GB)
2. `birlesik/hazirla.py stanford`, `birlesik/hazirla.py dvm`, sonra `birlesik/hazirla.py birlestir`
3. `birlesik/lojistik_kfold.py` : lojistik regresyon, 5 katlı çapraz doğrulama
4. `birlesik/egit.py 1 10` : ResNet-50, 10 epoch
5. `birlesik/test_et.py` ve `birlesik/grafik.py`
6. `birlesik/tani.py foto.jpg` : demo
