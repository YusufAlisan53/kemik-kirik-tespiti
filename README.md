# kemik kirik tespiti projesi

medikal goruntu isleme dersi icin rontgen goruntulerinden kemik hasari (saglam / kirik / catlak) tespiti projesi

## kullanilan veri setleri
- **10 kirik/catlak turu (~1.125 rontgen — v1 & v2):** https://www.kaggle.com/datasets/pkdarabi/bone-break-classification-image-dataset/data
- **kirik / saglam (~10.500 rontgen — v3):** https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data
- **hibrit 3 sinif (v4 — ana model):** yukaridaki iki veri seti birlestirilerek **3 etiket** (`Saglam`, `Kirik`, `Catlak`) olusturuldu

## modeller ve etiketler
- **v4 (ana model — 3 etiket: `Saglam`, `Kirik`, `Catlak`):** DenseNet121 Fine-Tuning -> resmi test setinde **%98.29 accuracy**, **0.9871 ROC-AUC**. arayuzde `Kirik` tespit ederse altina otomatik olarak v2 ile olasi kirik alt turlerini de ekliyor
- **v3 (2 etiket: `fractured`, `not fractured`):** DenseNet121 Fine-Tuning -> resmi test setinde **%98.61 accuracy**, **0.9997 ROC-AUC**
- **v2 (10 kirik turu):** DenseNet121 + CLAHE Fine-Tuning -> **%35.4 accuracy** (veri seti kucuk oldugu icin sadece alt tur tahmini icin kullaniliyor)
- **v1 (10 kirik turu baz modeller):** Ozel CNN, MobileNetV2, PCA+SVM (%42.2), PCA+RF, SelectKBest+KNN

## dosyalar ne ise yariyor
- `notebooks/` -> v1, v2, v3 ve v4 kaggle egitim kodlari
- `app/app.py` -> offline calisan turkce streamlit arayuzu (varsayilan olarak **v4 + alt tur** aciliyor, ustten diger modeller de secilebilir)
- `models/` -> egitilmis `.keras` model dosyalari ve sinif etiket json dosyalari
- `outputs/` -> tum confusion matrix, roc egrileri, egitim grafikleri ve `.csv` sonuc tablolari
- `test_rontgenler/` -> arayuzu hemen denemek icin ornek rontgen goruntuleri

## kurulum ve calistirma (hic bisey kurulu degilse)
1. python 3.12 kurulu degilse buradan **Python Install Manager (MSIX)** indirip kurabilirsin (kurulumda `y/n` sorarsa `y` demek yeterli):
   https://www.python.org/ftp/python/pymanager/python-manager-26.4.msix
2. repoyu indirip klasore cikarabilirsin
3. klasorun icine girip yukaridaki adres cubuguna `cmd` yazarak terminali orada acabilirsin
4. acilan ekrana sirayla su komutlari yapistirman yeterli:

once python 3.12 ve kutuphaneleri kurmak icin (1 kere yapilmasi yeterli):
```
py install 3.12
```
```
py -3.12 -m pip install -r requirements.txt
```

sonra arayuzu acmak icin:
```
py -3.12 -m streamlit run app/app.py
```

tarayici otomatik acilacak, `test_rontgenler/` klasorundeki veya kendi rontgen fotograflarini yukleyip deneyebilirsin (email sorarsa bos enter ile gecebilirsin)

## v4 (3 sinif: saglam / kirik / catlak) sonuclari
v4 confusion matrix (%98.29 test accuracy):
![v4 confusion matrix](outputs/confusion_matrix_v4_3sinif.png)

v4 ROC egrileri (0.9871 ortalama AUC):
![v4 roc](outputs/roc_egrisi_v4_3sinif.png)
