# kemik kirik tespiti projesi

medikal goruntu isleme dersi icin rontgen goruntulerinden kemik kirik catlak tespiti projesi

## kullanilan veri setleri
- **v1 & v2 (10 kirik turu — ~1.125 rontgen):** https://www.kaggle.com/datasets/pkdarabi/bone-break-classification-image-dataset/data
- **v3 (kirik / saglam — ~10.500 rontgen, ana model):** https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data

## dosyalar ne ise yariyor
- `notebooks/kemik_kirik_egitim_kaggle.ipynb` -> v1 egitim kodu (ozel cnn, mobilenetv2, pca + svm/rf, selectkbest + knn)
- `notebooks/kemik_kirik_egitim_v2_finetune.ipynb` -> v2 egitim kodu (densenet121 + clahe + 2 asamali fine-tuning)
- `notebooks/kemik_kirik_egitim_v3_multiregion.ipynb` -> v3 egitim kodu (10.500 rontgen + densenet121 fine-tuning -> **%98.61 test accuracy**)
- `app/app.py` -> offline calisan turkce streamlit arayuzu (v3, v1 ve v2 arasi gecis yapilabiliyor)
- `models/` -> egitilmis model dosyalari (`en_iyi_model_v3.keras`, `en_iyi_model.keras`, `en_iyi_model_v2.keras`, sinif jsonlari)
- `outputs/` -> tum grafikler (confusion matrix, roc egrileri, on isleme ornegi, pca, egitim grafikleri) ve sonuc tablolari (`model_karsilastirma.csv`, `sonuc_v2.csv`, `sonuc_v3.csv`)

## egitim sonuclari
- **v1 (10 sinif baz modeller):** en iyi `MobileNetV2 + PCA + SVM` -> **%42.2 accuracy** (0.80 ROC-AUC)
- **v2 (10 sinif DenseNet121 Fine-Tuning):** egitimde %65+ cikti ama dogrulamada **%35.4 accuracy** (0.76 ROC-AUC) kaldi (veri seti 10 sinif icin kucuk oldugundan overfitting oldu)
- **v3 (10.500 rontgen DenseNet121 Fine-Tuning — ana model):** resmi test setinde **%98.61 accuracy**, **%98.72 precision**, **%98.52 recall**, **%98.60 F1-score**, **0.9997 ROC-AUC**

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

tarayici otomatik acilacak, ustten **v3** (veya v1/v2) secip rontgen fotografi yukleyerek deneyebilirsin (email sorarsa bos enter ile gecebilirsin)

## grafikler ve arayuzden ekran goruntuleri
v3 egitim / dogrulama grafikleri (%98.61 test accuracy):
![v3 egitim grafikleri](outputs/egitim_grafikleri_v3.png)

v3 confusion matrix:
![v3 confusion matrix](outputs/confusion_matrix_v3_DenseNet121.png)

v1 demo (MobileNetV2):
![v1 demo](outputs/demo_ekran_v1_mobilenetv2.jpg)

v2 demo (DenseNet121 Fine-Tuning):
![v2 demo](outputs/demo_ekran_v2_densenet121.jpg)
