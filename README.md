# kemik kirik tespiti projesi

medikal goruntu isleme dersi icin rontgen goruntulerinden kemik kirik catlak tespiti projesi

## veri seti
kaggle dan aldik 10 tane kirik turu var
https://www.kaggle.com/datasets/pkdarabi/bone-break-classification-image-dataset/data

## dosyalar ne ise yariyor
- `notebooks/kemik_kirik_egitim_kaggle.ipynb` -> v1 egitim kodu (ozel cnn, mobilenetv2, pca + svm/rf, selectkbest + knn)
- `notebooks/kemik_kirik_egitim_v2_finetune.ipynb` -> v2 egitim kodu (densenet121 + clahe + 2 asamali fine-tuning)
- `app/app.py` -> offline calisan turkce streamlit arayuzu (v1 ve v2 arasi gecis yapilabiliyor)
- `models/` -> egitilmis model dosyalari (`en_iyi_model.keras`, `en_iyi_model_v2.keras`, `class_names.json`)
- `outputs/` -> tum grafikler (confusion matrix, roc egrileri, on isleme ornegi, pca, egitim grafikleri) ve sonuc tablolari (`model_karsilastirma.csv`, `sonuc_v2.csv`)

## su ana kadarki sonuclar
- **v1 (baz modeller):** en iyi `MobileNetV2 + PCA + SVM` -> **%42.2 accuracy** (0.80 ROC-AUC), `MobileNetV2` -> **%35.6 accuracy**
- **v2 (DenseNet121 Fine-Tuning):** egitimde %65+ cikti ama dogrulamada **%35.4 accuracy** (0.76 ROC-AUC) kaldi (veri seti 10 sinif icin kucuk oldugundan overfitting oluyor)
- daha buyuk rontgen veri seti onerdi ai onu deneyecegim https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data %90-95 bandini yakalamak gerekiyor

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

tarayici otomatik acilacak, ustten v1 veya v2 secip rontgen fotografi yukleyerek deneyebilirsin (email sorarsa bos enter ile gecebilirsin)

## arayuzden ekran goruntuleri
v1 (MobileNetV2):
![v1 demo](outputs/demo_ekran_v1_mobilenetv2.jpg)

v2 (DenseNet121 Fine-Tuning):
![v2 demo](outputs/demo_ekran_v2_densenet121.jpg)
