# Proje: Dermoskopik lezyon segmentasyonu + ABCD hata analizi
Klasik görüntü işleme, derin öğrenme YOK. Python + OpenCV.
Amaç: Kendi maskemle uzman maskesinden ABCD özelliklerini ayrı ayrı hesaplayıp
segmentasyon hatasının (Dice) ABCD sapmasına (ΔABCD) etkisini ölçmek.

## Akış
1. preprocess.py: DullRazor kıl giderme (blackhat + inpaint), vinyet/köşe maskesi, CLAHE (LAB L kanalı)
2. segment.py: Otsu eşikleme (mavi kanal veya gri), morfoloji (açma/kapama, delik doldurma), merkeze yakın en büyük bileşen
3. abcd.py: A (iki eksende asimetri), B (düzensizlik: P²/4πA), C (6 dermoskopik renk sayısı), D (eşdeğer çap, piksel)
4. evaluate.py: Dice, Jaccard, duyarlılık, özgüllük; ΔABCD; results/*.csv
5. figures.py: Rapor/README için PNG'ler figures/ klasörüne (300 dpi)

## Veri
data/PH2/ ve data/ISIC2017/ (ISIC test seti). data/ .gitignore'da, tarama.

## Kurallar
- Kısa, modüler, yorumlu kod. Parametreler src/config.py'de.
- Her script tek komutla çalışsın: python src/xxx.py --dataset ph2
- Uzun açıklama yazma, sadece kodu yaz. Kodu çalıştırma, kullanıcı çalıştırır.

## Git
- Her dosya/özellik tamamlanınca Conventional Commits formatında commit mesajı öner (feat/fix/docs/refactor).
- Commit mesajları İngilizce, kısa ve açıklayıcı (örn. feat: add DullRazor hair removal).
